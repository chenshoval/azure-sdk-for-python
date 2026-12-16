# ------------------------------------
# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.
# ------------------------------------
"""Exercise edge target scoping through the real sync and async client request builders."""

import json
from unittest.mock import MagicMock, Mock
from urllib.parse import urlsplit

import httpx2
import pytest
from azure.core.pipeline.transport import AsyncHttpTransport, HttpTransport
from azure.core.rest import HttpResponse

from azure.ai.projects import AIProjectClient
from azure.ai.projects.aio import AIProjectClient as AsyncAIProjectClient
from azure.ai.projects.models import AgentTargetReference, EdgeAgentTarget, EdgeMafHarness, PromptAgentDefinition
from foundry_features_header_test_base import AsyncFakeCredential, FAKE_ENDPOINT, FakeCredential

MODEL_BINDING = "sample-connection/sample-model"
TARGET = EdgeAgentTarget(
    cluster_base_url="https://cluster.example.invalid",
    extension_client_id="11111111-1111-4111-8111-111111111111",
    extension_tenant_id="22222222-2222-4222-8222-222222222222",
)
HEADERS = {
    "x-ms-oai-backend-host": TARGET.cluster_base_url,
    "x-ms-oai-entra-client-id": TARGET.extension_client_id,
    "x-ms-oai-entra-tenant-id": TARGET.extension_tenant_id,
}


def _json_response(data):
    response = Mock(spec=HttpResponse, status_code=200, headers={}, content_type="application/json")
    response.json.return_value = data
    response.text.return_value = json.dumps(data)
    return response


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.asyncio
async def test_edge_agent_create_invoke_and_create_again(asynchronous):
    transport = MagicMock(spec=AsyncHttpTransport if asynchronous else HttpTransport)
    if asynchronous:
        project = AsyncAIProjectClient(FAKE_ENDPOINT, AsyncFakeCredential(), transport=transport)
    else:
        project = AIProjectClient(FAKE_ENDPOINT, FakeCredential(), transport=transport)

    requests = []

    def create_version(request, **kwargs):
        requests.append(request)
        body = json.loads(request.content)
        assert request.method == "POST"
        assert "Foundry-Features" not in request.headers
        name = urlsplit(request.url).path.split("/")[-2]
        if name == "cloud-sample":
            assert body == {"definition": {"kind": "prompt", "model": "deployment"}}
            assert not any(key in request.headers for key in HEADERS)
        else:
            assert name == "edge-sample"
            assert body == {"definition": {"kind": "prompt", "model": MODEL_BINDING, "harness": {"type": "edge_maf"}}}
            assert {k: request.headers[k] for k in HEADERS} == HEADERS
        return _json_response({"name": name, "version": str(len(requests)), "definition": body["definition"]})

    def invoke(request):
        assert request.url.path.endswith("/openai/v1/responses")
        body = json.loads(request.content)
        assert body["store"] is False
        assert "conversation" not in body
        assert "previous_response_id" not in body
        assert body["agent_reference"] == {
            "name": "edge-sample",
            "type": "agent_reference",
            "version": "1",
        }
        assert not any(k in request.headers for k in HEADERS)
        assert "Foundry-Features" not in request.headers
        return httpx2.Response(200, json={"id": "response-id", "object": "response", "output": []})

    transport.send.side_effect = create_version
    http_client = (httpx2.AsyncClient if asynchronous else httpx2.Client)(transport=httpx2.MockTransport(invoke))
    openai = project.get_openai_client(api_key="unused", http_client=http_client)
    definition = PromptAgentDefinition(model=MODEL_BINDING, harness=EdgeMafHarness())
    caller_headers = {"x-caller": "preserved"}
    try:
        result = project.agents.create_version(
            agent_name="edge-sample", definition=definition, target=TARGET, headers=caller_headers
        )
        first = await result if asynchronous else result
        assert isinstance(first.definition.harness, EdgeMafHarness)
        assert caller_headers == {"x-caller": "preserved"}
        assert requests[0].headers["x-caller"] == "preserved"

        result = openai.responses.create(
            input="Hello",
            store=False,
            extra_body={"agent_reference": {"name": first.name, "type": "agent_reference", "version": first.version}},
        )
        response = await result if asynchronous else result
        assert response.id == "response-id"

        result = project.agents.create_version(
            agent_name=first.name, definition=definition, target=TARGET, headers=caller_headers
        )
        second = await result if asynchronous else result
        assert second.version == "2"
        assert requests[0].url == requests[1].url

        result = project.agents.create_version(
            agent_name="cloud-sample", definition=PromptAgentDefinition(model="deployment")
        )
        cloud = await result if asynchronous else result
        assert cloud.name == "cloud-sample"
    finally:
        if asynchronous:
            await openai.close()
            await project.close()
        else:
            openai.close()
            project.close()


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.asyncio
async def test_agent_get_and_list_return_optional_readonly_target(asynchronous):
    cloud = {"object": "agent", "id": "cloud-agent", "name": "cloud-agent"}
    edge = {"object": "agent", "id": "edge-agent", "name": "edge-agent", "target": {"id": "registered-target"}}
    transport = MagicMock(spec=AsyncHttpTransport if asynchronous else HttpTransport)

    def read(request, **kwargs):
        assert request.method == "GET"
        assert not any(key in request.headers for key in HEADERS)
        path = urlsplit(request.url).path
        if path.endswith("/agents"):
            return _json_response({"data": [edge, cloud]})
        if path.endswith("/agents/edge-agent"):
            return _json_response(edge)
        assert path.endswith("/agents/cloud-agent")
        return _json_response(cloud)

    transport.send.side_effect = read
    if asynchronous:
        async with AsyncAIProjectClient(FAKE_ENDPOINT, AsyncFakeCredential(), transport=transport) as project:
            bound = await project.agents.get("edge-agent")
            unbound = await project.agents.get("cloud-agent")
            listed = [item async for item in project.agents.list()]
    else:
        with AIProjectClient(FAKE_ENDPOINT, FakeCredential(), transport=transport) as project:
            bound = project.agents.get("edge-agent")
            unbound = project.agents.get("cloud-agent")
            listed = list(project.agents.list())

    listed_bound, listed_unbound = listed
    for agent in (bound, listed_bound):
        assert isinstance(agent.target, AgentTargetReference)
        assert agent.target.id == "registered-target"
        assert agent.target.as_dict() == {"id": "registered-target"}
        assert agent.target.as_dict(exclude_readonly=True) == {}
        assert "target" not in agent.as_dict(exclude_readonly=True)
    for agent in (unbound, listed_unbound):
        assert agent.name == "cloud-agent"
        assert agent.target is None
        assert "target" not in agent.as_dict()


def test_edge_target_preserves_explicit_headers_and_raw_body():
    transport = MagicMock(spec=HttpTransport)
    transport.send.side_effect = RuntimeError("request captured")
    headers = {"X-MS-OAI-BACKEND-HOST": "https://override.example.invalid", "Foundry-Features": "caller-value"}
    with AIProjectClient(FAKE_ENDPOINT, FakeCredential(), transport=transport, allow_preview=True) as project:
        body = {"definition": {"kind": "prompt", "model": MODEL_BINDING, "harness": {"type": "edge_maf"}}}
        with pytest.raises(RuntimeError, match="request captured"):
            project.agents.create_version("edge-sample", body, target=TARGET, headers=headers)
    request = transport.send.call_args.args[0]
    assert json.loads(request.content) == body
    assert request.headers["x-ms-oai-backend-host"] == headers["X-MS-OAI-BACKEND-HOST"]
    assert request.headers["Foundry-Features"] == headers["Foundry-Features"]
    assert "x-ms-oai-entra-client-id" not in headers


@pytest.mark.parametrize("client_id", ["", "one\r\ntwo", "one\ntwo", None])
def test_invalid_edge_target_is_not_sent(client_id):
    target = EdgeAgentTarget(
        cluster_base_url=TARGET.cluster_base_url,
        extension_client_id=client_id,
        extension_tenant_id=TARGET.extension_tenant_id,
    )
    transport = MagicMock(spec=HttpTransport)
    with AIProjectClient(FAKE_ENDPOINT, FakeCredential(), transport=transport) as project:
        with pytest.raises(TypeError if client_id is None else ValueError, match="x-ms-oai-entra-client-id"):
            project.agents.create_version(
                "edge-sample",
                definition=PromptAgentDefinition(model=MODEL_BINDING, harness=EdgeMafHarness()),
                target=target,
            )
    transport.send.assert_not_called()
