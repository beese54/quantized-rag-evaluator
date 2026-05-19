"""
Phoenix tracer initialization for LlamaIndex instrumentation.

Call init_phoenix_tracer() once at process startup, before any LlamaIndex code runs.
LlamaIndexInstrumentor auto-captures all retrieve and synthesize spans via OpenTelemetry.
"""

from __future__ import annotations


def init_phoenix_tracer(project_name: str, host: str = "127.0.0.1", port: int = 6006):
    from openinference.instrumentation.llama_index import LlamaIndexInstrumentor
    from openinference.semconv.resource import ResourceAttributes
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.sdk import trace as trace_sdk
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor

    resource = Resource({ResourceAttributes.PROJECT_NAME: project_name})
    tracer_provider = trace_sdk.TracerProvider(resource=resource)
    exporter = OTLPSpanExporter(endpoint=f"http://{host}:{port}/v1/traces")
    tracer_provider.add_span_processor(SimpleSpanProcessor(exporter))
    LlamaIndexInstrumentor().instrument(tracer_provider=tracer_provider)
    print(f"Phoenix tracer initialized → http://{host}:{port} (project: {project_name})")
    return tracer_provider
