from .about import AboutPage
from .evaluation import EvaluationPage
from .explorer import ExplorerPage
from .overview import OverviewPage
from .prediction import PredictionPage
from .results import ResultsPage
from .sentiment import SentimentPage
from .text_analytics import TextAnalyticsPage

PAGES = {
    "overview": OverviewPage,
    "explorer": ExplorerPage,
    "text": TextAnalyticsPage,
    "sentiment": SentimentPage,
    "evaluation": EvaluationPage,
    "prediction": PredictionPage,
    "results": ResultsPage,
    "about": AboutPage,
}
