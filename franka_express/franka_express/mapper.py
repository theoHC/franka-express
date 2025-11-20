"""Handle mapping stage."""


class Mapper:
    """Object for determining contents and arrangement of scene."""

    def __init__(self, node, interface):
        """Initialize mapper."""
        self.node = node
        self.interface = interface

    async def arucomap(self):
        """
        Find aruco-tagged train cars and track section.

        Track and train information will be pre-measured and assigned based on
        tag ID.

        Returns
        -------
        List of car info dicts
        String name of length of track
        Float length of track

        """
        pass
