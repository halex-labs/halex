import os

import pytest
from dotenv import load_dotenv

from halex.decision import DecisionModel, NoulQuestion


@pytest.mark.api
def test_jev_noul_roundtrip():
    load_dotenv()
    if not os.getenv("TYPESAFE_API_KEY"):
        pytest.skip("TYPESAFE_API_KEY not set")

    dm = DecisionModel()
    probs = dm.nouls(
        state={"sub_task": "Write a poem about the deep ocean."},
        questions={
            "fits": NoulQuestion("Is a nature poetry specialist suitable for this sub-task?"),
            "unfit": NoulQuestion("Is a SQL query specialist suitable for this sub-task?"),
        },
        purpose="live-test",
    )
    assert probs["fits"] > probs["unfit"]
    assert dm.call_log[0].model
