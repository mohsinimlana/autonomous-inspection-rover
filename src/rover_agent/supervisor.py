"""ReAct-style Agentic AI Mission Supervisor with pluggable free local LLM (Ollama) and deterministic policy backends."""

from __future__ import annotations

import json
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Protocol

from .tools import TOOL_SCHEMAS, RoverSimulationRuntime


@dataclass
class AgentStep:
    step_index: int
    thought: str
    tool_name: str
    arguments: dict[str, Any]
    observation: dict[str, Any]


@dataclass
class MissionReport:
    objective: str
    completed: bool
    stations_inspected: list[str]
    incidents: list[dict[str, Any]]
    distance_traveled_m: float
    sim_duration_s: float
    slam_pose_rmse_m: float
    map_coverage_pct: float
    dynamic_replans: int
    collisions: int
    final_battery_pct: float
    safety_blocks: int
    steps: list[AgentStep] = field(default_factory=list)

    def to_markdown(self) -> str:
        lines = [
            "# Autonomous Inspection Mission Report",
            "",
            f"- **Objective**: {self.objective}",
            f"- **Status**: `{'COMPLETED' if self.completed else 'INCOMPLETE'}`",
            f"- **Stations Inspected**: `{len(self.stations_inspected)}` ({', '.join(self.stations_inspected)})",
            f"- **Anomalies Logged**: `{len(self.incidents)}`",
            f"- **Distance Traveled**: `{self.distance_traveled_m:.2f} m` in `{self.sim_duration_s:.1f} s` simulated",
            f"- **SLAM Localization RMSE**: `{self.slam_pose_rmse_m:.4f} m` (`{self.map_coverage_pct:.1f}%` plant mapped)",
            f"- **Dynamic Hazard Replans**: `{self.dynamic_replans}` | **Collisions**: `{self.collisions}`",
            f"- **Final Battery**: `{self.final_battery_pct:.1f}%` | **Safety Guard Blocks**: `{self.safety_blocks}`",
            "",
            "## Detected Incidents",
            "",
        ]
        if not self.incidents:
            lines.append("No anomalies detected.")
        else:
            for inc in self.incidents:
                lines.append(
                    f"- **{inc['incident_id']} ({inc['station_id']} — {inc['severity']})**: "
                    f"{inc['summary']} -> *Action*: {inc['recommended_action']}"
                )
        lines.extend(["", "## Agentic ReAct Trace", ""])
        for st in self.steps:
            lines.append(f"{st.step_index}. **{st.tool_name}**(`{json.dumps(st.arguments)}`) — {st.thought}")
        return "\n".join(lines) + "\n"


class MissionPolicy(Protocol):
    def next_action(self, state: dict[str, Any]) -> tuple[str, str, dict[str, Any]] | None:
        """Return (thought, tool_name, arguments) or None when mission is complete."""


class DeterministicReActPolicy:
    """Zero-cost, reproducible ReAct state policy for deterministic CI and offline robotics execution."""

    def next_action(self, state: dict[str, Any]) -> tuple[str, str, dict[str, Any]] | None:
        if state["docked_complete"]:
            return None

        # Pending unlogged anomalies take immediate priority
        if state["pending_incidents"]:
            inc = state["pending_incidents"][0]
            return (
                f"Detected {inc['severity']} anomaly at {inc['station_id']}; logging structured incident report.",
                "log_incident",
                inc,
            )

        # Low battery forces immediate dock return
        if state["battery_pct"] <= 22.0 and not state["docked_complete"]:
            return (
                f"Battery at {state['battery_pct']:.1f}% approaching reserve threshold; returning to DOCK-0.",
                "return_to_dock",
                {},
            )

        # Plan station visiting order first
        if state["planned_sequence"] is None:
            return (
                "Computing shortest inspection route across all plant stations from DOCK-0.",
                "plan_inspection_sequence",
                {},
            )

        # Inspect current station if arrived and not yet inspected
        if state["at_station"] and state["at_station"] not in state["inspected"]:
            sid = state["at_station"]
            return (
                f"Arrived at {sid}; capturing RGB gauge and LWIR thermal frames for CV inspection.",
                "inspect_station",
                {"station_id": sid},
            )

        # Navigate to next unvisited station
        remaining = [sid for sid in state["planned_sequence"] if sid not in state["inspected"]]
        if remaining:
            nxt = remaining[0]
            return (
                f"Dispatching autonomous Nav2 transit to next scheduled station {nxt}.",
                "navigate_to_station",
                {"station_id": nxt},
            )

        # All stations inspected -> return to charging dock
        return (
            "All scheduled plant stations inspected and verified; returning to charging dock DOCK-0.",
            "return_to_dock",
            {},
        )


class OllamaToolPolicy:
    """
    Free local open-weights LLM tool-calling backend via Ollama (`http://localhost:11434/api/chat`).
    Automatically falls back to DeterministicReActPolicy if no local Ollama daemon is running.
    """

    def __init__(self, model: str = "qwen2.5:7b", endpoint: str = "http://localhost:11434/api/chat") -> None:
        self.model = model
        self.endpoint = endpoint
        self._fallback = DeterministicReActPolicy()

    def next_action(self, state: dict[str, Any]) -> tuple[str, str, dict[str, Any]] | None:
        payload = {
            "model": self.model,
            "stream": False,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are an autonomous industrial inspection rover supervisor. "
                        "Choose the next single tool call based on the JSON state."
                    ),
                },
                {"role": "user", "content": json.dumps(state)},
            ],
            "tools": [{"type": "function", "function": s} for s in TOOL_SCHEMAS],
        }
        try:
            req = urllib.request.Request(
                self.endpoint,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=2.0) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            calls = body.get("message", {}).get("tool_calls") or []
            if calls:
                fn = calls[0]["function"]
                return (
                    body.get("message", {}).get("content") or f"LLM selected {fn['name']}",
                    fn["name"],
                    fn.get("arguments", {}),
                )
        except Exception:
            pass
        return self._fallback.next_action(state)


class MissionSupervisor:
    """Orchestrates the Observe -> Think -> Tool Call -> Verify ReAct inspection loop."""

    def __init__(self, runtime: RoverSimulationRuntime, policy: MissionPolicy | None = None) -> None:
        self.runtime = runtime
        self.policy = policy or DeterministicReActPolicy()

    def run_mission(self, objective: str, max_steps: int = 40) -> MissionReport:
        state: dict[str, Any] = {
            "objective": objective,
            "planned_sequence": None,
            "at_station": None,
            "inspected": [],
            "pending_incidents": [],
            "battery_pct": self.runtime.battery_pct,
            "docked_complete": False,
        }
        steps: list[AgentStep] = []

        for idx in range(1, max_steps + 1):
            state["battery_pct"] = round(self.runtime.battery_pct, 1)
            action = self.policy.next_action(state)
            if action is None:
                break
            thought, tool_name, args = action
            obs = self.runtime.execute_tool(tool_name, args)
            steps.append(AgentStep(idx, thought, tool_name, args, obs))

            if not obs.get("ok"):
                if obs.get("blocked_by_safety"):
                    # Safety guardrail intervened -> return to dock safely
                    state["battery_pct"] = self.runtime.battery_pct
                continue

            if tool_name == "plan_inspection_sequence":
                state["planned_sequence"] = obs["sequence"]
            elif tool_name == "navigate_to_station":
                state["at_station"] = args["station_id"]
            elif tool_name == "inspect_station":
                sid = args["station_id"]
                if sid not in state["inspected"]:
                    state["inspected"].append(sid)
                sg = obs["scene_graph"]
                for anom in sg["active_anomalies"]:
                    if anom["type"] == "pressure_gauge":
                        state["pending_incidents"].append({
                            "station_id": sid,
                            "severity": anom["severity"],
                            "summary": f"Dial pressure gauge measured {anom['reading_bar']:.2f} bar (conf {anom['confidence']:.2f})",
                            "recommended_action": "Throttle upstream intake valve and dispatch pressure technician",
                        })
                    elif anom["type"] == "thermal_hotspot":
                        state["pending_incidents"].append({
                            "station_id": sid,
                            "severity": anom["severity"],
                            "summary": f"LWIR thermal hotspot peaked at {anom['peak_temp_c']:.1f} C ({anom['blob_count']} cluster)",
                            "recommended_action": "Schedule immediate bearing lubrication and vibration check",
                        })
            elif tool_name == "log_incident":
                if state["pending_incidents"]:
                    state["pending_incidents"].pop(0)
            elif tool_name == "return_to_dock":
                state["docked_complete"] = True

        safety_blocks = sum(1 for a in self.runtime.safety.audit_log if not a["allowed"])
        return MissionReport(
            objective=objective,
            completed=state["docked_complete"],
            stations_inspected=list(self.runtime.visited_stations),
            incidents=list(self.runtime.incidents),
            distance_traveled_m=round(self.runtime.distance_traveled_m, 2),
            sim_duration_s=round(self.runtime.sim_time_s, 1),
            slam_pose_rmse_m=round(self.runtime.slam.mean_pose_rmse(), 4),
            map_coverage_pct=round(self.runtime.slam.mapped_coverage_ratio() * 100.0, 1),
            dynamic_replans=self.runtime.replans,
            collisions=self.runtime.collisions,
            final_battery_pct=round(self.runtime.battery_pct, 1),
            safety_blocks=safety_blocks,
            steps=steps,
        )
