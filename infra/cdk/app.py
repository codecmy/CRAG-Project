"""AWS CDK app for Corrective RAG on ECS Fargate."""

from __future__ import annotations

import os

from aws_cdk import App, Environment
from stacks.data_stack import CragDataStack
from stacks.network_stack import CragNetworkStack
from stacks.service_stack import CragServiceStack

app = App()

env = Environment(
    account=os.getenv("CDK_DEFAULT_ACCOUNT"),
    region=os.getenv("CDK_DEFAULT_REGION", "us-east-1"),
)
deploy_env = app.node.try_get_context("env") or "dev"
clerk_publishable_key = app.node.try_get_context("clerk_publishable_key") or ""

network = CragNetworkStack(app, f"CragNetwork-{deploy_env}", env=env, deploy_env=deploy_env)
data = CragDataStack(
    app,
    f"CragData-{deploy_env}",
    env=env,
    deploy_env=deploy_env,
    vpc=network.vpc,
    data_sg=network.data_sg,
)
CragServiceStack(
    app,
    f"CragService-{deploy_env}",
    env=env,
    deploy_env=deploy_env,
    vpc=network.vpc,
    alb_sg=network.alb_sg,
    backend_sg=network.backend_sg,
    frontend_sg=network.frontend_sg,
    qdrant_sg=network.qdrant_sg,
    data_sg=network.data_sg,
    postgres_secret=data.postgres_secret,
    redis_endpoint=data.redis_endpoint,
    qdrant_efs=data.qdrant_efs,
    qdrant_access_point=data.qdrant_access_point,
    uploads_bucket=data.uploads_bucket,
    groq_secret=data.groq_secret,
    tavily_secret=data.tavily_secret,
    clerk_secret=data.clerk_secret,
    clerk_publishable_key=clerk_publishable_key,
)

app.synth()
