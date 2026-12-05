"""Select one prepared mapping publication for a fixed-time planning request."""
from .runtime import MappingReadView, MappingService


class MappingSourceError(RuntimeError):
    """Refuse a planning source without substituting another world."""
    def __init__(self, code: str, message: str) -> None:
        self.code = code
        super().__init__(message)


def check_occupancy_publication(source: MappingService, view: MappingReadView) -> None:
    """Check original observation age and source health for either consumer."""
    settings = source.settings
    rgbd = settings.source == 'rgbd'
    if rgbd and not settings.automatic_robot_filter:
        raise MappingSourceError('unavailable', 'RGB-D occupancy requires robot self-filtering')
    if view.timestamp is None:
        raise MappingSourceError('unavailable', 'No accepted occupancy publication')
    age_limit = min(settings.stale_after, settings.max_frame_age) if rgbd else settings.stale_after
    if not 0 <= view.evaluated_at - view.timestamp < age_limit:
        raise MappingSourceError('stale', 'Original mapping observation is stale or future-dated')
    if not view.health['fresh']:
        raise MappingSourceError('unavailable', 'Mapping is not healthy and fresh')
    if view.generation != source.generation:
        raise MappingSourceError('unusable', 'Mapping publication belongs to a different generation')


def select_mapping_publication(source: MappingService) -> MappingReadView:
    """Freeze the obstacle product at global planning admission."""
    view = source.snapshot()
    packet = view.obstacles
    if packet is None:
        raise MappingSourceError('unavailable', 'No accepted obstacle publication')
    check_occupancy_publication(source, view)
    settings = source.settings
    rgbd = settings.source == 'rgbd'
    if ((rgbd and not packet.boxes) or len(packet.boxes) > settings.max_obstacles
            or view.timestamp + view.evidence_ttl <= view.evaluated_at
            or any(box.expires_at <= view.evaluated_at for box in packet.boxes)):
        raise MappingSourceError('unusable', 'Missing RGB-D occupancy, expired evidence or exceeded obstacle budget')
    return view
