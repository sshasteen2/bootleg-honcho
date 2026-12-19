"""Service for assembling a peer's representation (profile card + observations)."""

from uuid import UUID

from bootleg_honcho.domain.models import PeerRepresentation
from bootleg_honcho.storage.base import StorageBackend


class RepresentationService:
    """Returns a peer's evolving representation built by the background deriver."""

    def __init__(self, storage: StorageBackend) -> None:
        self.storage = storage

    async def get_representation(
        self, workspace_id: UUID, peer_id: UUID, limit: int = 50
    ) -> PeerRepresentation | None:
        peer = await self.storage.get_peer(workspace_id, peer_id)
        if peer is None:
            return None
        observations = await self.storage.list_observations(workspace_id, peer_id, limit=limit)
        summary = peer.summary or (
            f"No derived summary yet for {peer.name}."
            if not observations
            else " ".join(o.content for o in observations[:5])
        )
        return PeerRepresentation(
            peer=peer,
            summary=summary,
            observation_count=len(observations),
            observations=observations,
        )
