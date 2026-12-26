"""DBBench tools on a fresh MySQL 8 container for each Transfer episode."""

import json
import math
import os
import re
import secrets
import subprocess
import time

IMAGE = os.getenv("E9_DB_IMAGE", "mysql:8")
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {arg: schema},
                "required": [arg],
                "additionalProperties": False,
            },
        },
    }
    for name, description, arg, schema in (
        ("execute_sql", "Execute one SQL statement and return its result.", "query", {"type": "string"}),
        (
            "commit_final_answer",
            "Submit the final answers after completing all operations.",
            "answers",
            {"type": "array", "items": {"type": "string"}},
        ),
    )
]
SYSTEM = """Use the MySQL database to complete the request. Use execute_sql with one
statement per call. Table fields are TEXT. You have 15 calls including submission.
Call commit_final_answer to finish. For a question submit the exact answer as a
one-element string array. For a modification the final database contents are graded
and the submitted text can be anything. Use the tools to submit, not plain text."""


def equivalent(actual, expected):
    if actual == expected:
        return True
    try:
        return math.isclose(float(actual), float(expected), abs_tol=0.01, rel_tol=0)
    except ValueError:
        return False


class Episode:
    def __init__(self, row):
        self.row = row
        self.turn = 0
        initial = row["initial"]
        self.table = initial["table"]
        self.columns = ", ".join(f"`{c}`" for c in initial["columns"])
        info = f"The name of this table is {self.table}, and the headers of this table are "
        prompt = (
            "Additional table information about the question: "
            + info
            + ",".join(initial["columns"])
            + ".\nQuestion: "
            + row["prompt"]
            + "\n"
        )
        self.initial = dict(
            messages=[dict(role="system", content=SYSTEM), dict(role="user", content=prompt)], tools=TOOLS
        )

        self.password = secrets.token_hex(16)
        self.cid = subprocess.check_output(
            [
                "docker",
                "run",
                "--pull=never",
                "-d",
                "--network=none",
                "-e",
                "MYSQL_RANDOM_ROOT_PASSWORD=yes",
                "-e",
                "MYSQL_DATABASE=transfer",
                "-e",
                "MYSQL_USER=solver",
                "-e",
                f"MYSQL_PASSWORD={self.password}",
                IMAGE,
                "--local-infile=OFF",
            ],
            text=True,
        ).strip()
        try:
            # TCP excludes the temporary socket-only server used during bootstrap.
            for _ in range(120):
                if self.execute("SELECT 1").returncode == 0:
                    break
                time.sleep(1)
            else:
                raise TimeoutError(f"MySQL did not start in {self.cid}")
            schema = ", ".join(f"`{c}` TEXT" for c in initial["columns"])
            values = ", ".join(
                "(" + ", ".join("'" + v.replace("'", "''") + "'" for v in data) + ")"
                for data in initial["rows"]
            )
            self.execute(
                f"CREATE TABLE `{self.table}` ({schema});INSERT INTO `{self.table}` VALUES {values}"
            ).check_returncode()
        except BaseException:
            self.close()
            raise

    def execute(self, sql):
        return subprocess.run(
            [
                "docker",
                "exec",
                "-i",
                "-e",
                f"MYSQL_PWD={self.password}",
                self.cid,
                "mysql",
                "--no-defaults",
                "--protocol=tcp",
                "-h127.0.0.1",
                "-usolver",
                "--binary-mode",
                "--local-infile=0",
                "--batch",
                "-N",
                "--raw",
                "--default-character-set=utf8mb4",
                "transfer",
            ],
            input=sql + "\n",
            encoding="utf8",
            capture_output=True,
            timeout=60,
        )

    def state(self):
        result = self.execute(f"SELECT JSON_ARRAY({self.columns}) FROM `{self.table}`")
        result.check_returncode()
        return sorted(map(json.loads, result.stdout.splitlines()))

    def correct(self, answers):
        ref = self.row["reference"]
        if "scalar" in ref:
            return len(answers) == 1 and equivalent(str(answers[0]).strip(), ref["scalar"])
        return self.state() == sorted(ref["final_rows"])

    def interact(self, message):
        self.turn += 1
        call = message["tool_calls"][0]
        fn = call["function"]
        reward, status = 0.0, "running"
        try:
            args = json.loads(fn["arguments"])
            if fn["name"] == "commit_final_answer":
                reward = float(self.correct(args["answers"]))
                status, text = "completed", "Submitted."
            elif fn["name"] == "execute_sql":
                sql = args["query"].strip().removesuffix(";")
                if (
                    ";" in sql
                    or "\\" in sql
                    or "\n" in sql
                    or "\r" in sql
                    or not re.match(r"(?i)^(select|with|insert|update|show|describe|desc|explain)\b", sql)
                ):
                    text = "Error: use one single-line query, INSERT or UPDATE."
                else:
                    result = self.execute(sql)
                    if result.returncode:
                        text = result.stderr.strip()
                    else:
                        text = str([tuple(line.split("\t")) for line in result.stdout.splitlines()])
            else:
                text = "Error: invalid function."
        except (ValueError, KeyError, TypeError):
            text = "Error: invalid arguments."
        except subprocess.TimeoutExpired:
            text = "Error: SQL execution timed out."
        if self.turn >= 15 and status == "running":
            status = "task limit reached"
        if len(text) > 800:
            text = text[:800] + "[TRUNCATED]"
        return dict(
            finish=status != "running",
            status=status,
            reward=reward,
            messages=[dict(role="tool", tool_call_id=call["id"], content=text)],
        )

    def close(self):
        subprocess.run(["docker", "rm", "-fv", self.cid], check=True, stdout=subprocess.DEVNULL)


def open_task(row):
    return Episode(row)


def verify(row):
    ref = row["reference"]
    for key in ("copied_sql", "sql"):
        episode = open_task(row)
        try:
            if episode.state() != sorted(row["initial"]["rows"]):
                raise ValueError("initial table mismatch")
            result = episode.execute(ref[key])
            result.check_returncode()
            answers = result.stdout.splitlines()
            if "scalar" in ref and len(answers) != 1:
                raise ValueError("expected a scalar")
            if episode.correct(answers) != (key == "sql"):
                raise ValueError(f"{key} disagrees with expected grade")
        finally:
            episode.close()
    return dict(passed=True, engine=IMAGE, resets=2, reference=1, copied=0)
