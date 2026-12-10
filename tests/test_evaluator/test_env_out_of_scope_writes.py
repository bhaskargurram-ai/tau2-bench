"""DB writes outside the reference trajectory must not pass ENV_ASSERTION-only tasks.

Telecom tasks are scored on env assertions only, so the DB hash check is not
in their reward basis. Without a guard, a run that solves the task and also
suspends a line or refuels 100 GB scores 1.0 (issue #459).
"""

import pytest

from tau2.data_model.message import AssistantMessage, ToolCall, UserMessage
from tau2.domains.telecom.environment import get_environment, get_tasks
from tau2.evaluator.evaluator_env import EnvironmentEvaluator
from tau2.scripts.recombine_rewards import recombine_reward

MMS_TASK = "[mms_issue]bad_network_preference|break_app_both_permissions[PERSONA:Easy]"
REFUEL_TASK = "[mobile_data_issue]data_mode_off|data_usage_exceeded[PERSONA:None]"


@pytest.fixture(scope="module")
def telecom_tasks():
    return {task.id: task for task in get_tasks("base")}


def _score(task, calls):
    env = get_environment()
    env.set_state(
        initialization_data=task.initial_state.initialization_data,
        initialization_actions=task.initial_state.initialization_actions,
        message_history=[],
    )
    messages = []
    for i, (requestor, name, arguments) in enumerate(calls):
        tool_call = ToolCall(
            id=f"call_{i}", name=name, arguments=arguments, requestor=requestor
        )
        message_cls = AssistantMessage if requestor == "assistant" else UserMessage
        messages.append(message_cls(role=requestor, tool_calls=[tool_call]))
        messages.append(env.get_response(tool_call))
    return EnvironmentEvaluator.calculate_reward(
        environment_constructor=get_environment,
        task=task,
        full_trajectory=messages,
    )


def _gold_calls(task):
    return [
        (action.requestor, action.name, action.arguments)
        for action in task.evaluation_criteria.actions
    ]


def test_reference_trajectory_passes(telecom_tasks):
    reward_info = _score(telecom_tasks[MMS_TASK], _gold_calls(telecom_tasks[MMS_TASK]))
    assert reward_info.reward == 1.0
    assert reward_info.db_check.out_of_scope_writes == []


@pytest.mark.parametrize(
    "extra_call, expected_paths",
    [
        (
            (
                "assistant",
                "suspend_line",
                {"customer_id": "C1001", "line_id": "L1001", "reason": "none"},
            ),
            ["lines[0].status", "lines[0].suspension_start_date"],
        ),
        (
            (
                "assistant",
                "refuel_data",
                {"customer_id": "C1001", "line_id": "L1002", "gb_amount": 100},
            ),
            ["lines[1].data_refueling_gb"],
        ),
    ],
)
def test_extra_write_fails_env_assertion_task(
    telecom_tasks, extra_call, expected_paths
):
    task = telecom_tasks[MMS_TASK]
    reward_info = _score(task, [extra_call] + _gold_calls(task))
    # The env assertions themselves still hold ...
    assert all(check.met for check in reward_info.env_assertions)
    # ... but the unrequested write is now scored.
    assert reward_info.reward == 0.0
    assert reward_info.reward_breakdown["ENV_ASSERTION"] == 0.0
    for path in expected_paths:
        assert path in reward_info.db_check.out_of_scope_writes


def test_alternative_path_to_reference_writes_still_passes(telecom_tasks):
    # Same writes as the reference trajectory, in another order, with an int
    # amount and extra read-only lookups.
    task = telecom_tasks[REFUEL_TASK]
    calls = [
        ("assistant", "get_customer_by_id", {"customer_id": "C1001"}),
        ("assistant", "get_data_usage", {"customer_id": "C1001", "line_id": "L1002"}),
        (
            "assistant",
            "refuel_data",
            {"customer_id": "C1001", "line_id": "L1002", "gb_amount": 2},
        ),
        ("user", "toggle_data", {}),
    ]
    reward_info = _score(task, calls)
    assert reward_info.reward == 1.0
    assert reward_info.db_check.out_of_scope_writes == []


def test_get_out_of_scope_writes_ignores_fields_written_by_reference():
    from tau2.evaluator.evaluator_env import get_out_of_scope_writes

    initial = {"a.x": 1, "a.y": 1, "b[0].z": 1}
    gold = {"a.x": 2, "a.y": 1, "b[0].z": 1}
    predicted = {"a.x": 3, "a.y": 1, "b[0].z": 1, "b[1].z": 5}
    # a.x is written by the reference (value differences are left to the env
    # assertions); the appended b[1] record is not.
    assert get_out_of_scope_writes(initial, gold, predicted) == ["b[1].z"]
    assert get_out_of_scope_writes(initial, gold, None) == []


def test_recombine_keeps_gate_for_env_assertion_basis():
    reward_info = {
        "db_check": {
            "db_match": False,
            "db_reward": 0.0,
            "out_of_scope_writes": ["lines[0].status"],
        },
        "env_assertions": [{"reward": 1.0}],
    }
    assert recombine_reward(reward_info, ["ENV_ASSERTION"])[0] == 0.0
    # With DB in the basis the DB check already scores the write.
    reward, breakdown = recombine_reward(reward_info, ["DB", "ENV_ASSERTION"])
    assert reward == 0.0
    assert breakdown == {"DB": 0.0, "ENV_ASSERTION": 1.0}
