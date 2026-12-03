import logging
from collections.abc import Iterator
from contextlib import contextmanager

from opentelemetry import trace
from opentelemetry.context import Context
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter

logger = logging.getLogger(__name__)
_PROVIDER_INITIALIZED = False


def init_telemetry(service_name: str = "tactical-football-ai", enable_console_export: bool = False) -> trace.Tracer:
    global _PROVIDER_INITIALIZED
    if not _PROVIDER_INITIALIZED:
        provider = TracerProvider(resource=Resource.create({"service.name": service_name}))
        if enable_console_export:
            provider.add_span_processor(BatchSpanProcessor(ConsoleSpanExporter()))
        trace.set_tracer_provider(provider)
        _PROVIDER_INITIALIZED = True
    return trace.get_tracer(service_name)


@contextmanager
def traced_stage(
    span_name: str,
    attributes: dict[str, str | int | float] | None = None,
    context: Context | None = None,
) -> Iterator[trace.Span]:
    tracer = init_telemetry()
    with tracer.start_as_current_span(span_name, context=context) as span:
        if attributes:
            for k, v in attributes.items():
                span.set_attribute(k, v)
        yield span
