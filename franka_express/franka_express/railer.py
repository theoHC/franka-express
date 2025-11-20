"""Handle railing of cars."""

from franka_express.conductor import Conductor


class Railer:
    """Rails cars based on track location and car info."""

    def __init__(self, conductor: Conductor, interface):
        """Initialize railer."""
        self.conductor = conductor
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
        # For loop over the cars
        for i in range(len(cars)):
            # get the target spot of the car
            trackfraction = i / (len(cars) + 1)

            trackoffsetlen = tracklen * trackfraction
            # pick up the car
            pass
        pass
