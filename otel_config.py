# otel_config.py
from __future__ import annotations
import os
from opentelemetry import trace
from opentelemetry.sdk.resources import Resource, SERVICE_NAME, SERVICE_VERSION
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter, SimpleSpanProcessor
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

def init_otel(service_name: str = "personaiagent", service_version: str | None = None):
    resource = Resource.create({
        SERVICE_NAME: service_name,
        **({SERVICE_VERSION: service_version} if service_version else {})
    })

    provider = TracerProvider(resource=resource)
    trace.set_tracer_provider(provider)

    # Allow override via env; default to local collector
    base = os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://localhost:4318").rstrip("/")
    endpoint = f"{base}/v1/traces"

    try:
        exporter = OTLPSpanExporter(endpoint=endpoint, timeout=3)
        provider.add_span_processor(BatchSpanProcessor(exporter))
    except Exception:
        # Fallback so your app still runs and you can see spans in stdout
        provider.add_span_processor(SimpleSpanProcessor(ConsoleSpanExporter()))

    # Name your instrumentation scope (usually your package/module)
    return trace.get_tracer("personaiagent")
