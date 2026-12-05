import os

TABLE_CLASSIFY = 0
TABLE_ROUTE = 1
TABLE_L2 = 2

QUEUE_BEST_EFFORT = 0
QUEUE_HIGH = 1
QUEUE_MEDIUM = 2
QUEUE_LOW = 3
QUEUES = (QUEUE_BEST_EFFORT, QUEUE_HIGH, QUEUE_MEDIUM, QUEUE_LOW)

DSCP_CLASS_PRIORITY = 5000
DSCP_QUEUE_MAP = {
    46: QUEUE_HIGH,
    34: QUEUE_HIGH,
    18: QUEUE_MEDIUM,
    16: QUEUE_MEDIUM,
    48: QUEUE_MEDIUM,
    8:  QUEUE_LOW,
    10: QUEUE_LOW,
}

QUEUE_OVERRIDE_PRIORITY = 6000
ROUTE_PRIORITY = 10000
BLOCK_PRIORITY = 30000

COOKIE_TAG = 0xA6 << 56
COOKIE_TAG_MASK = 0xFF << 56
COOKIE_KIND_RAW = 0x01 << 48
COOKIE_KIND_ACTION = 0x02 << 48
COOKIE_ID_MASK = (1 << 48) - 1
COOKIE_FULL_MASK = (1 << 64) - 1


def action_cookie(action_id):
    return COOKIE_TAG | COOKIE_KIND_ACTION | (action_id & COOKIE_ID_MASK)


def raw_cookie(user_cookie=0):
    return COOKIE_TAG | COOKIE_KIND_RAW | (int(user_cookie) & COOKIE_ID_MASK)


def is_agent_cookie(cookie):
    return (int(cookie or 0) & COOKIE_TAG_MASK) == COOKIE_TAG


# Seconds between statistics polls (OpenFlow and the data-plane exporter).
# One agent step should be at least this long. Set with SDN_POLL_INTERVAL.
POLL_INTERVAL = max(0.5, float(os.getenv('SDN_POLL_INTERVAL', '5')))
