"""VPC, subnets, ALB, and least-privilege security groups."""

from __future__ import annotations

from aws_cdk import Stack, aws_ec2 as ec2
from constructs import Construct


class CragNetworkStack(Stack):
    def __init__(self, scope: Construct, construct_id: str, *, deploy_env: str, **kwargs) -> None:
        super().__init__(scope, construct_id, **kwargs)

        self.vpc = ec2.Vpc(
            self,
            "CragVpc",
            max_azs=2,
            nat_gateways=1 if deploy_env == "dev" else 2,
            subnet_configuration=[
                ec2.SubnetConfiguration(
                    name="Public", subnet_type=ec2.SubnetType.PUBLIC, cidr_mask=24
                ),
                ec2.SubnetConfiguration(
                    name="Private", subnet_type=ec2.SubnetType.PRIVATE_WITH_EGRESS, cidr_mask=24
                ),
                ec2.SubnetConfiguration(
                    name="Isolated", subnet_type=ec2.SubnetType.PRIVATE_ISOLATED, cidr_mask=24
                ),
            ],
        )

        self.alb_sg = ec2.SecurityGroup(
            self, "AlbSg", vpc=self.vpc, allow_all_outbound=True,
            description="Public ALB for CRAG frontend and API",
        )
        self.alb_sg.add_ingress_rule(ec2.Peer.any_ipv4(), ec2.Port.tcp(80), "HTTP")
        self.alb_sg.add_ingress_rule(ec2.Peer.any_ipv4(), ec2.Port.tcp(443), "HTTPS")

        self.backend_sg = ec2.SecurityGroup(
            self, "BackendSg", vpc=self.vpc, allow_all_outbound=True,
            description="FastAPI backend",
        )
        self.backend_sg.add_ingress_rule(self.alb_sg, ec2.Port.tcp(8000), "ALB to backend")

        self.frontend_sg = ec2.SecurityGroup(
            self, "FrontendSg", vpc=self.vpc, allow_all_outbound=True,
            description="React SPA behind nginx",
        )
        self.frontend_sg.add_ingress_rule(self.alb_sg, ec2.Port.tcp(80), "ALB to frontend")
        # nginx proxies /api/ to backend over the private network.
        self.backend_sg.add_ingress_rule(self.frontend_sg, ec2.Port.tcp(8000), "nginx to backend")

        self.qdrant_sg = ec2.SecurityGroup(
            self, "QdrantSg", vpc=self.vpc, allow_all_outbound=True,
            description="Qdrant vector store",
        )
        self.qdrant_sg.add_ingress_rule(self.backend_sg, ec2.Port.tcp(6333), "backend to Qdrant")

        self.data_sg = ec2.SecurityGroup(
            self, "DataSg", vpc=self.vpc, allow_all_outbound=True,
            description="Postgres, Redis, EFS",
        )
        self.data_sg.add_ingress_rule(self.backend_sg, ec2.Port.tcp(5432), "backend to Postgres")
        self.data_sg.add_ingress_rule(self.backend_sg, ec2.Port.tcp(6379), "backend to Redis")
        self.data_sg.add_ingress_rule(self.qdrant_sg, ec2.Port.tcp(2049), "Qdrant to EFS")

        # ALB, listener and target groups live in CragServiceStack so target-group
        # references never create a cross-stack dependency cycle.
