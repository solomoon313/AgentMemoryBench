"""Install pinned ACE sources under a private namespace in the B7 venv."""

import os
import re
import sys
import sysconfig
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

from agentmemorybench.memories.ace import REVISION


def main():
    if sys.prefix == sys.base_prefix:
        raise SystemExit("Run setup inside the ACE virtual environment")
    target = Path(sysconfig.get_path("purelib")) / "amb_ace"
    target.mkdir(exist_ok=True)
    source = os.getenv("AMB_ACE_ZIP")
    if source:
        archive = Path(source)
    else:
        with urlopen(f"https://codeload.github.com/ace-agent/ace/zip/{REVISION}", timeout=120) as r:
            archive = BytesIO(r.read())
    with ZipFile(archive) as z:
        if z.comment.decode() != REVISION:
            raise ValueError("Expected the pinned GitHub ACE archive")
        prefix = f"ace-{REVISION}/"
        for name in z.namelist():
            rel = name.removeprefix(prefix)
            if rel not in {
                "LICENSE.txt",
                "llm.py",
                "utils.py",
                "logger.py",
                "playbook_utils.py",
            } and not (rel.startswith("ace/") and rel.endswith(".py")):
                continue
            path = target / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            text = z.read(name).decode("utf8")
            if path.suffix == ".py":
                text = (
                    "# AgentMemoryBench adaptation: namespaced imports and runtime settings.\n"
                    + text
                )
                text = re.sub(
                    r"(?m)^from (llm|logger|utils|playbook_utils) import ",
                    r"from amb_ace.\1 import ",
                    text,
                )
                if rel == "utils.py":
                    # Leave the unused offline evaluation tokenizer lazy.
                    text = (
                        text.replace("load_dotenv()\n", "")
                        .replace('enc = tiktoken.get_encoding("cl100k_base")', "")
                        .replace("enc.encode(", 'tiktoken.get_encoding("cl100k_base").encode(')
                    )
                if rel == "llm.py":
                    text = text.replace("retries_on_timeout=1000", "retries_on_timeout=1")
                    text = text.replace(
                        '"temperature": 0.0,',
                        '"temperature": 0.0, "extra_body": {"enable_thinking": False},',
                    )
                    text = text.replace(
                        "failed after {error_time - start_time:.2f}s: {e}",
                        "failed: {type(e).__name__}",
                    )
            path.write_text(text, encoding="utf8")
    (target / "__init__.py").write_text(f'REVISION = "{REVISION}"\n', encoding="utf8")
    from amb_ace.ace import Curator, Reflector

    print("Installed", Reflector.__module__, Curator.__module__, REVISION)


if __name__ == "__main__":
    main()
