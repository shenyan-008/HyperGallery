# PURPOSE: Enrich gallery result dictionaries with shared display metadata.
# WHEN: Any API returns files that will be rendered as Gallery thumbnail cards.
# MAINTAIN: Keep enrichment batched and independent from the files database session.
# DO NOT: Read source media or mutate persisted metadata.
from sqlalchemy import select


async def enrich_gallery_files_with_colors(file_dicts: list[dict]) -> list[dict]:
    """Attach the persisted dominant colors to every returned gallery file."""
    if not file_dicts:
        return file_dicts

    from models.database import FileColor, get_colors_db

    file_ids = [item["id"] for item in file_dicts]
    async with get_colors_db() as session:
        result = await session.execute(
            select(FileColor.file_id, FileColor.dominant_colors).where(
                FileColor.file_id.in_(file_ids)
            )
        )
        color_map = {
            file_id: dominant_colors or ""
            for file_id, dominant_colors in result.all()
        }

    for item in file_dicts:
        item["dominant_colors"] = color_map.get(item["id"], "")
    return file_dicts
