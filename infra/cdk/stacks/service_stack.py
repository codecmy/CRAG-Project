"""ECS Fargate services (backend, frontend, Qdrant), ALB routing, autoscaling, alarms."""

from __future__ import annotations

from aws_cdk import (
    CfnOutput,
    Duration,
    RemovalPolicy,
    Stack,
    aws_cloudwatch as cloudwatch,
    aws_ec2 as ec2,
    aws_ecr as ecr,
    aws_ecs as ecs,
    aws_efs as efs,
    aws_elasticloadbalancingv2 as elbv2,
    aws_logs as logs,
    aws_s3 as s3,
    aws_secretsmanager as secretsmanager,
)
from constructs import Construct


class CragServiceStack(Stack):
    def __init__(
        self,
        scope: Construct,
        construct_id: str,
        *,
        deploy_env: str,
        vpc: ec2.IVpc,
        alb_sg: ec2.ISecurityGroup,
        backend_sg: ec2.ISecurityGroup,
        frontend_sg: ec2.ISecurityGroup,
        qdrant_sg: ec2.ISecurityGroup,
        data_sg: ec2.ISecurityGroup,
        postgres_secret: secretsmanager.ISecret,
        redis_endpoint: str,
        qdrant_efs: efs.IFileSystem,
        qdrant_access_point: efs.AccessPoint,
        uploads_bucket: s3.IBucket,
        groq_secret: secretsmanager.ISecret,
        tavily_secret: secretsmanager.ISecret,
        clerk_secret: secretsmanager.ISecret,
        clerk_publishable_key: str = "",
        **kwargs,
    ) -> None:
        super().__init__(scope, construct_id, **kwargs)
        is_prod = deploy_env == "prod"
        private = ec2.SubnetSelection(subnet_type=ec2.SubnetType.PRIVATE_WITH_EGRESS)

        cluster = ecs.Cluster(
            self,
            "CragCluster",
            vpc=vpc,
            container_insights_v2=ecs.ContainerInsights.ENABLED,
            cluster_name=f"crag-{deploy_env}",
        )

        backend_repo = ecr.Repository(
            self,
            "BackendRepo",
            repository_name=f"crag/backend-{deploy_env}",
            image_tag_mutability=ecr.TagMutability.MUTABLE,
            removal_policy=RemovalPolicy.RETAIN,
        )
        frontend_repo = ecr.Repository(
            self,
            "FrontendRepo",
            repository_name=f"crag/frontend-{deploy_env}",
            image_tag_mutability=ecr.TagMutability.MUTABLE,
            removal_policy=RemovalPolicy.RETAIN,
        )
        qdrant_repo = ecr.Repository(
            self,
            "QdrantRepo",
            repository_name=f"crag/qdrant-{deploy_env}",
            image_tag_mutability=ecr.TagMutability.MUTABLE,
            removal_policy=RemovalPolicy.RETAIN,
        )

        # --------------------------- Backend ---------------------------
        backend_task = ecs.FargateTaskDefinition(
            self,
            "BackendTask",
            cpu=1024 if is_prod else 512,
            memory_limit_mib=2048 if is_prod else 1024,
            runtime_platform=ecs.RuntimePlatform(
                cpu_architecture=ecs.CpuArchitecture.X86_64,
                operating_system_family=ecs.OperatingSystemFamily.LINUX,
            ),
        )
        uploads_bucket.grant_read_write(backend_task.task_role)
        qdrant_efs.grant_root_access(backend_task.task_role)
        for secret in (groq_secret, tavily_secret, clerk_secret):
            secret.grant_read(backend_task.task_role)

        def shared_environment() -> dict[str, str]:
            return {
                "APP_ENV": deploy_env,
                "LOG_LEVEL": "INFO",
                "REQUIRE_AUTH": "true",
                "REQUIRE_REDIS": "true",
                "CLERK_PUBLISHABLE_KEY": clerk_publishable_key,
                "QDRANT_URL": f"http://qdrant.crag-{deploy_env}.local:6333",
                "REDIS_URL": f"redis://{redis_endpoint}/0",
                "STORAGE_BACKEND": "s3",
                "S3_BUCKET": uploads_bucket.bucket_name,
                "AWS_REGION": self.region,
                "GROQ_MODEL": "openai/gpt-oss-120b",
                "GROQ_FAST_MODEL": "openai/gpt-oss-20b",
                "UPPER_TH": "0.7",
                "LOWER_TH": "0.3",
                "RETRIEVER_K": "4",
                "MAX_FILTER_CALLS": "8",
                "RATE_GLOBAL_GROQ_PER_MINUTE": "16",
                "RATE_GLOBAL_GROQ_MAIN_PER_MINUTE": "8",
                "RATE_GLOBAL_GROQ_FAST_PER_MINUTE": "9",
            }

        def postgres_secrets() -> dict[str, ecs.Secret]:
            return {
                "POSTGRES_HOST": ecs.Secret.from_secrets_manager(postgres_secret, "host"),
                "POSTGRES_PORT": ecs.Secret.from_secrets_manager(postgres_secret, "port"),
                "POSTGRES_DB": ecs.Secret.from_secrets_manager(postgres_secret, "dbname"),
                "POSTGRES_USER": ecs.Secret.from_secrets_manager(postgres_secret, "username"),
                "POSTGRES_PASSWORD": ecs.Secret.from_secrets_manager(postgres_secret, "password"),
            }

        backend_log = logs.LogGroup(
            self, "BackendLogs", retention=logs.RetentionDays.ONE_MONTH
        )
        backend_container = backend_task.add_container(
            "Backend",
            image=ecs.ContainerImage.from_ecr_repository(backend_repo, "latest"),
            logging=ecs.LogDrivers.aws_logs(
                stream_prefix="backend", log_group=backend_log
            ),
            health_check=ecs.HealthCheck(
                command=["CMD-SHELL", "curl -fsS http://localhost:8000/healthz || exit 1"],
                interval=Duration.seconds(30),
                timeout=Duration.seconds(5),
                retries=3,
                start_period=Duration.seconds(40),
            ),
            environment=shared_environment(),
            secrets={
                **postgres_secrets(),
                "GROQ_API_KEY": ecs.Secret.from_secrets_manager(groq_secret),
                "TAVILY_API_KEY": ecs.Secret.from_secrets_manager(tavily_secret),
                "CLERK_SECRET_KEY": ecs.Secret.from_secrets_manager(clerk_secret),
            },
        )
        backend_container.add_port_mappings(ecs.PortMapping(container_port=8000))

        backend_service = ecs.FargateService(
            self,
            "BackendService",
            cluster=cluster,
            task_definition=backend_task,
            desired_count=1,
            vpc_subnets=private,
            security_groups=[backend_sg],
            assign_public_ip=False,
            min_healthy_percent=100,
            max_healthy_percent=200,
        )

        # --------------------------- Ingestion worker ---------------------------
        worker_task = ecs.FargateTaskDefinition(
            self,
            "WorkerTask",
            cpu=1024 if is_prod else 512,
            memory_limit_mib=2048 if is_prod else 1024,
            runtime_platform=ecs.RuntimePlatform(
                cpu_architecture=ecs.CpuArchitecture.X86_64,
                operating_system_family=ecs.OperatingSystemFamily.LINUX,
            ),
        )
        uploads_bucket.grant_read_write(worker_task.task_role)
        worker_log = logs.LogGroup(
            self, "WorkerLogs", retention=logs.RetentionDays.ONE_MONTH
        )
        worker_task.add_container(
            "Worker",
            image=ecs.ContainerImage.from_ecr_repository(backend_repo, "latest"),
            command=["python", "-m", "app.worker"],
            logging=ecs.LogDrivers.aws_logs(
                stream_prefix="worker", log_group=worker_log
            ),
            environment=shared_environment(),
            secrets=postgres_secrets(),
        )
        worker_service = ecs.FargateService(
            self,
            "WorkerService",
            cluster=cluster,
            task_definition=worker_task,
            desired_count=1,
            vpc_subnets=private,
            security_groups=[backend_sg],
            assign_public_ip=False,
            min_healthy_percent=0,
            max_healthy_percent=100,
        )

        # --------------------------- Qdrant ---------------------------
        qdrant_task = ecs.FargateTaskDefinition(
            self,
            "QdrantTask",
            cpu=1024 if is_prod else 512,
            memory_limit_mib=2048 if is_prod else 1024,
            volumes=[
                ecs.Volume(
                    name="qdrant-data",
                    efs_volume_configuration=ecs.EfsVolumeConfiguration(
                        file_system_id=qdrant_efs.file_system_id,
                        transit_encryption="ENABLED",
                        authorization_config=ecs.AuthorizationConfig(
                            access_point_id=qdrant_access_point.access_point_id
                        ),
                    ),
                )
            ],
        )
        qdrant_container = qdrant_task.add_container(
            "Qdrant",
            image=ecs.ContainerImage.from_ecr_repository(qdrant_repo, "latest"),
            logging=ecs.LogDrivers.aws_logs(
                stream_prefix="qdrant",
                log_group=logs.LogGroup(self, "QdrantLogs", retention=logs.RetentionDays.ONE_MONTH),
            ),
            environment={"QDRANT__SERVICE__HTTP_PORT": "6333"},
        )
        qdrant_container.add_port_mappings(ecs.PortMapping(container_port=6333))
        qdrant_container.add_mount_points(
            ecs.MountPoint(
                container_path="/qdrant/storage",
                source_volume="qdrant-data",
                read_only=False,
            )
        )
        qdrant_service = ecs.FargateService(
            self,
            "QdrantService",
            cluster=cluster,
            task_definition=qdrant_task,
            desired_count=1,
            vpc_subnets=private,
            security_groups=[qdrant_sg, data_sg],
            assign_public_ip=False,
        )
        # Service discovery so backend reaches Qdrant over Cloud Map inside the VPC.
        namespace = cluster.add_default_cloud_map_namespace(name=f"crag-{deploy_env}.local")
        backend_service.enable_cloud_map(cloud_map_namespace=namespace, name="backend")
        qdrant_service.enable_cloud_map(cloud_map_namespace=namespace, name="qdrant")

        # --------------------------- Frontend ---------------------------
        frontend_task = ecs.FargateTaskDefinition(
            self, "FrontendTask", cpu=256, memory_limit_mib=512
        )
        frontend_container = frontend_task.add_container(
            "Frontend",
            image=ecs.ContainerImage.from_ecr_repository(frontend_repo, "latest"),
            logging=ecs.LogDrivers.aws_logs(
                stream_prefix="frontend",
                log_group=logs.LogGroup(self, "FrontendLogs", retention=logs.RetentionDays.ONE_MONTH),
            ),
            environment={"BACKEND_UPSTREAM": "http://backend.crag-" + deploy_env + ".local:8000"},
        )
        frontend_container.add_port_mappings(ecs.PortMapping(container_port=80))
        frontend_service = ecs.FargateService(
            self,
            "FrontendService",
            cluster=cluster,
            task_definition=frontend_task,
            desired_count=1,
            vpc_subnets=private,
            security_groups=[frontend_sg, backend_sg],
            assign_public_ip=False,
        )

        # --------------------------- ALB routing ---------------------------
        alb = elbv2.ApplicationLoadBalancer(
            self,
            "CragAlb",
            vpc=vpc,
            internet_facing=True,
            security_group=alb_sg,
            idle_timeout=Duration.minutes(10),  # large PDF uploads + index job
        )
        CfnOutput(self, "AlbDns", value=alb.load_balancer_dns_name)
        listener = alb.add_listener("HttpListener", port=80, open=True)

        backend_tg = elbv2.ApplicationTargetGroup(
            self,
            "BackendTg",
            port=8000,
            protocol=elbv2.ApplicationProtocol.HTTP,
            vpc=vpc,
            targets=[backend_service],
            health_check=elbv2.HealthCheck(
                path="/healthz",
                healthy_http_codes="200",
                interval=Duration.seconds(30),
            ),
        )
        frontend_tg = elbv2.ApplicationTargetGroup(
            self,
            "FrontendTg",
            port=80,
            protocol=elbv2.ApplicationProtocol.HTTP,
            vpc=vpc,
            targets=[frontend_service],
            health_check=elbv2.HealthCheck(path="/", healthy_http_codes="200,302"),
        )
        listener.add_action(
            "ApiRoute",
            action=elbv2.ListenerAction.forward([backend_tg]),
            conditions=[elbv2.ListenerCondition.path_patterns(["/api/*"])],
            priority=1,
        )
        listener.add_action(
            "FrontendDefault",
            action=elbv2.ListenerAction.forward([frontend_tg]),
        )

        # --------------------------- Autoscaling & alarms ---------------------------
        scaling = backend_service.auto_scale_task_count(max_capacity=6 if is_prod else 2)
        scaling.scale_on_cpu_utilization(
            "CpuScaling", target_utilization_percent=70, scale_in_cooldown=Duration.minutes(2)
        )
        scaling.scale_on_request_count(
            "Alb5xxScaling",
            target_group=backend_tg,
            requests_per_target=100,
            scale_in_cooldown=Duration.minutes(2),
        )

        cloudwatch.Alarm(
            self,
            "Backend5xxAlarm",
            metric=backend_tg.metric(
                "HTTPCode_Target_5XX_Count",
                statistic="Sum",
                period=Duration.minutes(1),
            ),
            threshold=5,
            evaluation_periods=2,
            comparison_operator=cloudwatch.ComparisonOperator.GREATER_THAN_THRESHOLD,
        )

        rate_filter = logs.MetricFilter(
            self,
            "RateLimitMetricFilter",
            log_group=backend_log,
            metric_namespace="CRAG",
            metric_name="RateLimitExceeded",
            filter_pattern=logs.FilterPattern.literal("rate_limit_exceeded"),
            default_value=0,
        )
        ingest_fail_filter = logs.MetricFilter(
            self,
            "IngestFailedMetricFilter",
            log_group=worker_log,
            metric_namespace="CRAG",
            metric_name="IngestionFailed",
            filter_pattern=logs.FilterPattern.literal("Ingestion failed"),
            default_value=0,
        )
        cloudwatch.Alarm(
            self,
            "IngestionFailedAlarm",
            metric=ingest_fail_filter.metric(),
            threshold=3,
            evaluation_periods=2,
            comparison_operator=cloudwatch.ComparisonOperator.GREATER_THAN_THRESHOLD,
        )

        cloudwatch.Alarm(
            self,
            "RateLimitSpikeAlarm",
            metric=rate_filter.metric(),
            threshold=50,
            evaluation_periods=2,
            comparison_operator=cloudwatch.ComparisonOperator.GREATER_THAN_THRESHOLD,
        )

        CfnOutput(self, "ApplicationUrl", value=f"http://{alb.load_balancer_dns_name}")
        CfnOutput(self, "BackendRepoUri", value=backend_repo.repository_uri)
        CfnOutput(self, "FrontendRepoUri", value=frontend_repo.repository_uri)
        CfnOutput(self, "QdrantRepoUri", value=qdrant_repo.repository_uri)
