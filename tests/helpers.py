from docqa.models import Document


def make_document(owner, title, text, **fields):
    """A document with its stored text, as the upload endpoint creates it (for tests that set up queue states)."""
    doc = Document.objects.create(owner=owner, title=title, **fields)
    doc.set_source_text(text)
    return doc
