from ml4microscopy.config import OBJECTIVES, CHANNEL_NAMES


def valid_section(channel, objective):
    if channel not in CHANNEL_NAMES:
        raise ValueError(f"channel must be one of {CHANNEL_NAMES}")
    if objective not in OBJECTIVES:
        raise ValueError(f"objective must be one of {OBJECTIVES}")
    
    return None