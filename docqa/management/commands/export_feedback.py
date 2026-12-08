import json

from django.core.management.base import BaseCommand

from docqa.models import Exchange


class Command(BaseCommand):
    help = (
        "Print rated answers as JSON, thumbs-down by default, as raw material for new cases in eval/answers.json. "
        "The output holds users' questions and answers, so treat it as private."
    )

    def add_arguments(self, parser):
        parser.add_argument("--rating", choices=["down", "up"], default="down")

    def handle(self, *args, **opts):
        rated = Exchange.objects.filter(rating=-1 if opts["rating"] == "down" else 1)
        cases = [
            {"q": e.question, "expected": [], "evidence": "", "answer_given": e.answer, "mode": e.mode}
            for e in rated.order_by("-id")
        ]
        self.stdout.write(json.dumps(cases, indent=1))
