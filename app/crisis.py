import re

CRISIS_REGEX = re.compile(
    r"\b("
    r"kill myself|want to die|suicide|end my life|"
    r"أنتحر|انتحار|أنهي حياتي|بموت|ما بدي عيش|"
    r"खुदکشی|مرنا چاہتا|جان ختم|"
    r"आत्महत्या|मरना चाहता हूं|जान देना|"
    r"മരിക്കണം|ആത്മഹത്യ|"
    r"magpakamatay|tapusin ang buhay ko"
    r")\b",
    re.IGNORECASE
)

def evaluate_crisis_rules(text: str) -> bool:
    return bool(CRISIS_REGEX.search(text))
