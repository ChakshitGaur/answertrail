import django.db.models.deletion
from django.db import migrations, models


def copy_text_out(apps, schema_editor):
    """Move each document's stored text into its own table, one document at a time (they can be megabytes)."""
    Document = apps.get_model("docqa", "Document")
    DocumentText = apps.get_model("docqa", "DocumentText")
    for pk in list(Document.objects.exclude(source_text="").values_list("pk", flat=True)):
        text = Document.objects.filter(pk=pk).values_list("source_text", flat=True).first()
        DocumentText.objects.create(document_id=pk, text=text)


def copy_text_back(apps, schema_editor):
    Document = apps.get_model("docqa", "Document")
    DocumentText = apps.get_model("docqa", "DocumentText")
    for row in DocumentText.objects.iterator():
        Document.objects.filter(pk=row.document_id).update(source_text=row.text)


class Migration(migrations.Migration):
    dependencies = [("docqa", "0005_ingest_queue")]

    operations = [
        migrations.CreateModel(
            name="DocumentText",
            fields=[
                ("id", models.BigAutoField(auto_created=True, primary_key=True, serialize=False, verbose_name="ID")),
                ("text", models.TextField()),
                (
                    "document",
                    models.OneToOneField(
                        on_delete=django.db.models.deletion.CASCADE, related_name="stored_text", to="docqa.document"
                    ),
                ),
            ],
        ),
        migrations.RunPython(copy_text_out, copy_text_back),
        migrations.RemoveField(model_name="document", name="source_text"),
    ]
