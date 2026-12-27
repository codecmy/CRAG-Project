"""RDS PostgreSQL 16, ElastiCache Redis, EFS for Qdrant, S3 uploads, and secrets."""

from __future__ import annotations

from aws_cdk import (
    CfnOutput,
    Duration,
    RemovalPolicy,
    Stack,
    aws_ec2 as ec2,
    aws_efs as efs,
    aws_elasticache as elasticache,
    aws_rds as rds,
    aws_s3 as s3,
    aws_secretsmanager as secretsmanager,
)
from constructs import Construct


class CragDataStack(Stack):
    def __init__(
        self,
        scope: Construct,
        construct_id: str,
        *,
        deploy_env: str,
        vpc: ec2.IVpc,
        data_sg: ec2.ISecurityGroup,
        **kwargs,
    ) -> None:
        super().__init__(scope, construct_id, **kwargs)
        is_prod = deploy_env == "prod"
        isolated = ec2.SubnetSelection(subnet_type=ec2.SubnetType.PRIVATE_ISOLATED)

        self.postgres = rds.DatabaseInstance(
            self,
            "CragPostgres",
            engine=rds.DatabaseInstanceEngine.postgres(
                version=rds.PostgresEngineVersion.VER_16_13
            ),
            instance_type=ec2.InstanceType.of(
                ec2.InstanceClass.BURSTABLE4_GRAVITON,
                ec2.InstanceSize.SMALL if is_prod else ec2.InstanceSize.MICRO,
            ),
            vpc=vpc,
            vpc_subnets=isolated,
            security_groups=[data_sg],
            allocated_storage=30 if is_prod else 20,
            storage_encrypted=True,
            multi_az=is_prod,
            database_name="crag",
            credentials=rds.Credentials.from_generated_secret("crag"),
            deletion_protection=is_prod,
            removal_policy=RemovalPolicy.RETAIN if is_prod else RemovalPolicy.DESTROY,
            backup_retention=Duration.days(7 if is_prod else 1),
        )
        self.postgres_secret = self.postgres.secret

        redis_subnets = vpc.select_subnets(subnet_type=ec2.SubnetType.PRIVATE_ISOLATED)
        subnet_group = elasticache.CfnSubnetGroup(
            self,
            "RedisSubnetGroup",
            description="Private isolated subnets for CRAG Redis",
            subnet_ids=redis_subnets.subnet_ids,
        )
        self.redis = elasticache.CfnCacheCluster(
            self,
            "CragRedis",
            cache_node_type="cache.t4g.micro",
            engine="redis",
            engine_version="7.1",
            num_cache_nodes=1,
            cluster_name=f"crag-redis-{deploy_env}",
            cache_subnet_group_name=subnet_group.ref,
            vpc_security_group_ids=[data_sg.security_group_id],
            transit_encryption_enabled=False,
            auto_minor_version_upgrade=True,
        )
        self.redis_endpoint = f"{self.redis.attr_redis_endpoint_address}:{self.redis.attr_redis_endpoint_port}"

        self.qdrant_efs = efs.FileSystem(
            self,
            "QdrantEfs",
            vpc=vpc,
            security_group=data_sg,
            encrypted=True,
            removal_policy=RemovalPolicy.RETAIN,
            lifecycle_policy=efs.LifecyclePolicy.AFTER_30_DAYS,
        )
        self.qdrant_access_point = self.qdrant_efs.add_access_point(
            "QdrantAccess",
            path="/qdrant",
            create_acl=efs.Acl(owner_uid="1000", owner_gid="1000", permissions="755"),
            posix_user=efs.PosixUser(uid="1000", gid="1000"),
        )

        self.uploads_bucket = s3.Bucket(
            self,
            "CragUploads",
            encryption=s3.BucketEncryption.S3_MANAGED,
            block_public_access=s3.BlockPublicAccess.BLOCK_ALL,
            enforce_ssl=True,
            removal_policy=RemovalPolicy.RETAIN if is_prod else RemovalPolicy.DESTROY,
            auto_delete_objects=not is_prod,
            lifecycle_rules=[
                s3.LifecycleRule(
                    transitions=[
                        s3.Transition(
                            storage_class=s3.StorageClass.INFREQUENT_ACCESS,
                            transition_after=Duration.days(90),
                        )
                    ]
                )
            ],
        )

        def external_secret(name: str, description: str) -> secretsmanager.Secret:
            return secretsmanager.Secret(
                self, name, description=description, removal_policy=RemovalPolicy.RETAIN
            )

        self.groq_secret = external_secret("GroqKey", "GROQ_API_KEY (populate after deploy)")
        self.tavily_secret = external_secret("TavilyKey", "TAVILY_API_KEY (populate after deploy)")
        self.clerk_secret = external_secret("ClerkSecretKey", "CLERK_SECRET_KEY")

        CfnOutput(self, "PostgresEndpoint", value=self.postgres.db_instance_endpoint_address)
        CfnOutput(self, "RedisEndpoint", value=self.redis_endpoint)
        CfnOutput(self, "UploadsBucket", value=self.uploads_bucket.bucket_name)
