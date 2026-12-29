import math


def haversine_km(lat1, lon1, lat2, lon2):
    """Straight-line distance in km between two coordinates."""
    # map applies the same finction to every item in the list
    # it puts the four numbers in a list and converts from degrees to radians
    lat1, lon1, lat2, lon2 = map(math.radians, [lat1, lon1, lat2, lon2])

    # this uses the haversine forumla
    a = (
        math.sin((lat2 - lat1) / 2) ** 2
        + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    )
    return 6371 * 2 * math.asin(math.sqrt(a))
