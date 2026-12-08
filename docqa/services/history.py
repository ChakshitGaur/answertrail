"""The saved chat of each user."""

from docqa.models import Document, Exchange

SHOWN = 50  # exchanges loaded back into the chat
REMOVED_TITLE = "(deleted document)"
REMOVED_TEXT = "The document this passage came from has been deleted."


def save(user, data: dict) -> Exchange:
    """Store one finished exchange and drop the oldest beyond the limit.

    The browser sends back what it showed, so a source is only kept if it names one of the user's own documents.
    """
    sources = [dict(s) for s in data.get("sources", [])]
    own = set(
        Document.objects.filter(owner=user, pk__in=[s["document_id"] for s in sources]).values_list("pk", flat=True)
    )
    for source in sources:
        if source["document_id"] not in own:  # deleted while the answer was being written
            source.update(document_title=REMOVED_TITLE, text=REMOVED_TEXT, page=None, page_end=None)
    exchange = Exchange.objects.create(user=user, **{**data, "sources": sources})
    mine = Exchange.objects.filter(user=user)
    for group in (mine.filter(rating=0), mine.exclude(rating=0)):  # rated answers are not pushed out by new ones
        keep = list(group.order_by("-id").values_list("pk", flat=True)[: Exchange.KEEP_PER_USER])
        group.exclude(pk__in=keep).delete()
    return exchange


def start_new_chat(user) -> None:
    """Clear the chat. Unrated answers are deleted; rated ones leave the screen but stay for review."""
    mine = Exchange.objects.filter(user=user)
    mine.filter(rating=0).delete()
    mine.update(in_chat=False)


def forget_document(document: Document) -> None:
    """Blank the passages of a document that is being deleted. Their numbers stay, so citations still line up."""
    for exchange in Exchange.objects.filter(user=document.owner):
        changed = False
        for source in exchange.sources:
            if source.get("document_id") == document.pk and source.get("text") != REMOVED_TEXT:
                source.update(document_title=REMOVED_TITLE, text=REMOVED_TEXT, page=None, page_end=None)
                changed = True
        if changed:
            exchange.save(update_fields=["sources"])
