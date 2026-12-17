# ------------------------------------
# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.
# ------------------------------------
"""
DESCRIPTION:
    Create and invoke a managed edge prompt agent on an enabled subscription, then
    read its target reference and create another version on the same target, using the async client.

USAGE:
    python sample_agent_edge_maf_async.py

    From the azure-ai-projects package directory, install the SDK and sample dependencies:
        python -m pip install -e . aiohttp python-dotenv

    Set FOUNDRY_PROJECT_ENDPOINT, FOUNDRY_MODEL_NAME, and EDGE_EXTENSION_RESOURCE_ID.
    EDGE_EXTENSION_RESOURCE_ID is the full Azure Resource Manager resource ID of the
    Agents and Tools extension on your Arc-enabled Kubernetes cluster (for example,
    a resource ID ending in /extensions/agents-and-tools). The Foundry account's
    managed identity must have access to that extension.
    FOUNDRY_MODEL_NAME must name an existing cluster binding in the form
    <connection-name>/<model-name>, not a bare cloud deployment name.

    Each run creates a uniquely named disposable agent. Keep the printed name for
    an authorized operator to clean up. Deletion by agent name is not supported
    on this route because the cluster may have independently authored versions.
"""

import asyncio
import os
from uuid import uuid4

from dotenv import load_dotenv

from azure.ai.projects.aio import AIProjectClient
from azure.ai.projects.models import EdgeMafHarness, PromptAgentDefinition
from azure.identity.aio import DefaultAzureCredential


async def main() -> None:
    load_dotenv()
    name = f"edge-sample-{uuid4().hex}"
    definition = PromptAgentDefinition(
        model=os.environ["FOUNDRY_MODEL_NAME"],
        instructions="Answer questions concisely.",
        harness=EdgeMafHarness(),
    )
    extension_id = os.environ["EDGE_EXTENSION_RESOURCE_ID"]

    async with (
        DefaultAzureCredential() as credential,
        AIProjectClient(endpoint=os.environ["FOUNDRY_PROJECT_ENDPOINT"], credential=credential) as project,
    ):
        print(f"Disposable agent: {name}. Keep this name for authorized operator cleanup.")
        first = await project.agents.create_version(agent_name=name, definition=definition, target=extension_id)
        print(f"Created {first.name}, version {first.version}")
        agent = await project.agents.get(agent_name=name)
        if agent.target is not None:
            print(f"Arc extension resource ID: {agent.target.id}")
        async with project.get_openai_client() as openai:
            response = await openai.responses.create(
                input="What makes a lunar eclipse possible?",
                store=False,
                extra_body={
                    "agent_reference": {"type": "agent_reference", "name": first.name, "version": first.version}
                },
            )
            print(response.output_text)

        definition.instructions = "Answer questions in one sentence."
        second = await project.agents.create_version(agent_name=name, definition=definition, target=extension_id)
        print(f"Created version {second.version}")


if __name__ == "__main__":
    asyncio.run(main())
