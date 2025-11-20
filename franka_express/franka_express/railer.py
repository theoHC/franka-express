"""Handle railing of cars."""


class Railer:
    """Rails cars based on track location and car info."""

    def __init__(self, node, interface):
        """Initialize railer."""
        self.node = node
        self.interface = interface

    async def rail(self, cars, trackframe: str, tracklen: float):
        """
        Rail cars onto track.

        Args:
        ----
        cars: list of dicts of car info
        trackframe: name of track frame
        tracklen: length of track in meters

        """
        pass
