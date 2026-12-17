from datetime import datetime
from zoneinfo import ZoneInfo


def get_vacancy_status(vacancy):
    now = datetime.now(ZoneInfo("Asia/Kolkata"))
    today = now.date().isoformat()

    start = vacancy.get("application_start")
    end = vacancy.get("application_end")
    end_time = vacancy.get("application_end_time_ist")
    status = vacancy.get("status")

    if status in ["cancelled", "closed"]:
        return status

    if end and today > end:
        return "closed"

    if start and today < start:
        return "upcoming"

    if end == today:
        if not end_time:
            return "deadline_today"

        if now.strftime("%H:%M") > end_time:
            return "closed"

    if status in ["announced", "upcoming_walk_in"]:
        return status

    if end and (start or status == "open"):
        return "open"

    return "not_verified"