import logging

from autogen_core import try_get_known_serializers_for_type
from autogen_ext.runtimes.grpc import GrpcWorkerAgentRuntime, GrpcWorkerAgentRuntimeHost

from ..messages import (
    CreateSpecialistRequest,
    ResearchComplete,
    ResearchFinding,
    ResearchRequest,
    ResearchTask,
    SpecialistCreatedNotification,
    SynthesisRequest,
)
from ..schemas import ResearchReport

logger = logging.getLogger(__name__)

# Every message type that crosses a worker boundary must be registered on all workers.
_MESSAGE_TYPES = [
    ResearchRequest,
    CreateSpecialistRequest,
    SpecialistCreatedNotification,
    ResearchTask,
    ResearchFinding,
    SynthesisRequest,
    ResearchComplete,
    ResearchReport,
]


def _register_serializers(worker: GrpcWorkerAgentRuntime) -> None:
    for msg_type in _MESSAGE_TYPES:
        for serializer in try_get_known_serializers_for_type(msg_type):
            worker.add_message_serializer(serializer)


async def start_host(address: str) -> GrpcWorkerAgentRuntimeHost:
    """Start the gRPC host that brokers messages between all workers."""
    host = GrpcWorkerAgentRuntimeHost(address=address)
    host.start()
    logger.info("gRPC host started on %s", address)
    return host


async def create_worker(host_address: str) -> GrpcWorkerAgentRuntime:
    """Create, start, and register all message serializers on a gRPC worker."""
    worker = GrpcWorkerAgentRuntime(host_address=host_address)
    await worker.start()
    _register_serializers(worker)
    logger.info("gRPC worker started → %s", host_address)
    return worker
