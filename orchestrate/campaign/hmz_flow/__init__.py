"""Resumable Goal-mode flow. EngineTailor owns deadlines and qualification."""
from hmz.flows import (
    Agent, AgentCollection, EnvCollection, FlowContext, FlowParams,
    GoalCommandAgentMixin, LocalEnv, flow,
)


class GoalAgent(Agent, GoalCommandAgentMixin):
    """Require a harness that implements an actual goal command."""


class Agents(AgentCollection):
    worker: GoalAgent


class Envs(EnvCollection):
    workspace: LocalEnv


@flow(agents=Agents, envs=Envs, params=FlowParams, resumable=True)
async def enginetailor_goal(
    task: str, *, agents: Agents, envs: Envs, params: FlowParams, ctx: FlowContext
) -> None:
    """Start a fresh goal session against the same durable EngineTailor contract.

    Resume carries flow state, not conversation history. The external controller
    reuses the exact epic and remaining absolute budget. A returned turn is not
    evidence that EngineTailor's trusted gate or campaign completion passed.
    """
    state = ctx.state
    state["attempt"] = (state["attempt"] if "attempt" in state else 0) + 1
    worker = agents["worker"]
    session = await worker.spawn()
    await worker.run(f"/goal {task}", session=session, env=envs["workspace"])
