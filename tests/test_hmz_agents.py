from dataclasses import dataclass, replace
import json
import os
import sys
from types import ModuleType, SimpleNamespace

import pytest

from orchestrate.campaign import hmz_runtime as runtime


@pytest.fixture
def sdk(monkeypatch):
    monkeypatch.delenv('ENGINETAILOR_AGENT_PROFILE', raising=False)
    @dataclass(frozen=True)
    class Config:
        model: str
        effort: str
        permission: str = ''
        service_tier: str = 'default'
        provider: str = ''
        asks: object = None
    @dataclass(frozen=True)
    class CodexConfig(Config):
        approvals: str = ''
    class Agent:
        def __init__(self, config, *, name=None):
            self.config = config
            self.handlers = []
            self.hooks = SimpleNamespace(on=lambda moment, callback: self.handlers.append(callback))
        def environment(self):
            return {}
        def hushed(self):
            return frozenset()
        def reconfigure(self, config):
            self.config = config
        def clone(self):
            return type(self)(self.config)
    class Driver:
        def __init__(self, parsed, kind, config, harness):
            self._kind, self._config = kind, config
            self.model, self.effort = parsed.model, parsed.effort
    agents = ModuleType('hmz.coganchor.agents')
    agents.CodexAgent = agents.ClaudeCodeAgent = Agent
    agents.CodexAgentConfig, agents.ClaudeCodeAgentConfig = CodexConfig, Config
    agents.Moment = SimpleNamespace(PERMISSION_REQUEST='request')
    agents.Verdict = lambda **kwargs: SimpleNamespace(**kwargs)
    backends = ModuleType('hmz.coganchor.backends')
    backends.named = lambda name: name
    harnesses = ModuleType('hmz.runtime.flowing.harnesses')
    harnesses.HarnessDriver = Driver
    specs = ModuleType('hmz.runtime.flowing.specs')
    def parse(values):
        backend, value = values[0].split('=', 1)[1].split('/', 1)
        model, _, effort = value.partition(':')
        return [SimpleNamespace(cli=backend, model=model, effort=effort)]
    specs.parse_agents = parse
    anchor = ModuleType('hmz.coganchor')
    anchor.backends = backends
    for name in ('hmz', 'hmz.runtime', 'hmz.runtime.flowing'):
        module = ModuleType(name)
        module.__path__ = []
        monkeypatch.setitem(sys.modules, name, module)
    for module in (agents, backends, harnesses, specs, anchor):
        monkeypatch.setitem(sys.modules, module.__name__, module)


def test_owner_opt_in_runs_claude_workers_at_bypass(sdk, monkeypatch):
    monkeypatch.setenv(runtime.CLAUDE_PERMISSION_ENV, 'bypass')
    driver = runtime.bounded_agent('claude/model-a:xhigh')
    agent = driver._kind(driver._config)
    assert (agent.config.permission, agent.config.asks) == ('bypass', False)
    agent.reconfigure(replace(agent.config, permission='workspace-write', asks=True))
    assert (agent.config.permission, agent.config.asks) == ('bypass', False)
    assert agent.clone().config.permission == 'bypass'


def test_bypass_opt_in_never_reaches_codex_or_an_unknown_mode(sdk, monkeypatch):
    monkeypatch.setenv(runtime.CLAUDE_PERMISSION_ENV, 'bypass')
    driver = runtime.bounded_agent('codex/model-a:xhigh')
    assert driver._kind(driver._config).config.permission == 'workspace-write'
    monkeypatch.setenv(runtime.CLAUDE_PERMISSION_ENV, 'auto')
    with pytest.raises(ValueError, match='workspace-write or bypass'):
        runtime.bounded_agent('claude/model-a:xhigh')


@pytest.mark.parametrize('backend', ['codex', 'claude'])
def test_both_drivers_keep_permissions_and_refuse_requests(sdk, backend):
    driver = runtime.bounded_agent(backend + '/model-a:xhigh')
    agent = driver._kind(driver._config)
    agent.reconfigure(replace(agent.config, permission='bypass', service_tier='fast'))
    assert agent.backend == backend
    assert agent.config.permission == 'workspace-write'
    assert agent.config.service_tier == 'default'
    assert agent.clone().config.permission == 'workspace-write'
    assert agent.stands_in() is None
    assert agent.handlers[0](None).refused
    if backend == 'codex':
        assert agent.config.approvals == 'never'


def test_profile_roles_do_not_inherit_each_others_credentials(sdk, tmp_path, monkeypatch):
    agents = {}
    for name, backend, key in [('first', 'claude', 'ANTHROPIC_AUTH_TOKEN'), ('second', 'codex', 'OPENAI_API_KEY')]:
        private = tmp_path / (name + '.env')
        private.write_text(key + '=sk-test-' + name + '\n')
        private.chmod(0o600)
        agents[name] = {'backend': backend, 'model': 'model-' + name, 'effort': 'xhigh',
                        'env_file': str(private), 'config_dir': str(tmp_path / name)}
    profile = tmp_path / 'agents.json'
    profile.write_text(json.dumps({'schema_version': 1, 'agents': agents,
        'roles': {'manager': 'first', 'worker': 'first', 'first_chaser': 'first', 'second_chaser': 'second'}}))
    monkeypatch.setenv('ENGINETAILOR_AGENT_PROFILE', str(profile))
    monkeypatch.setenv('OPENAI_API_KEY', 'sk-stale')
    monkeypatch.setenv('ANTHROPIC_AUTH_TOKEN', 'sk-stale')
    for role, backend, name, key, other in [
        ('first_chaser', 'claude', 'first', 'ANTHROPIC_AUTH_TOKEN', 'OPENAI_API_KEY'),
        ('second_chaser', 'codex', 'second', 'OPENAI_API_KEY', 'ANTHROPIC_AUTH_TOKEN')]:
        driver = runtime.bounded_agent(backend + '/model-' + name + ':xhigh', role=role)
        agent = driver._kind(driver._config)
        environment = {key: value for key, value in os.environ.items() if key not in agent.hushed()} | agent.environment()
        assert environment[key] == 'sk-test-' + name
        assert other not in environment
        assert 'sk-test' not in repr(driver._config)
    with pytest.raises(ValueError, match='differs'):
        runtime.bounded_agent('codex/another:xhigh', role='worker')
    # Explicit independent callers retain their own selection, rather than
    # silently becoming the profile's worker role.
    assert runtime.bounded_agent('codex/reviewer:high').model == 'reviewer'


def test_named_routing_is_rejected_before_optional_sdk_import():
    with pytest.raises(ValueError, match='backend/model'):
        runtime.bounded_agent('claude@route/model:xhigh')


def test_legacy_goal_health_uses_the_selected_worker_config(sdk, tmp_path, monkeypatch):
    import time
    from orchestrate import codex_goal_state
    home = tmp_path / 'worker-config'
    profile = tmp_path / 'agents.json'
    profile.write_text(json.dumps({'schema_version': 1,
        'agents': {'one': {'backend': 'codex', 'model': 'model-a', 'effort': 'high', 'config_dir': str(home)}},
        'roles': {role: 'one' for role in ('manager', 'worker', 'first_chaser', 'second_chaser')}}))
    monkeypatch.setenv('ENGINETAILOR_AGENT_PROFILE', str(profile))
    monkeypatch.setenv('CODEX_HOME', str(tmp_path / 'stale-config'))
    run = SimpleNamespace(watch=lambda callback: None, start=lambda: None, wait=lambda seconds: True,
                          close=lambda: None, raised=None, epic=None)
    module = ModuleType('hmz.sdk')
    module.Hmz = lambda workspace: SimpleNamespace(run=lambda *args, **kwargs: run)
    monkeypatch.setitem(sys.modules, 'hmz.sdk', module)
    observed = []
    def goal(**kwargs):
        observed.append(kwargs['database'])
        return True
    monkeypatch.setattr(codex_goal_state, 'goal_was_created', goal)
    receipt = runtime.run_goal(workspace=tmp_path, task='fixed task', agent='codex/model-a:high',
                               deadline=time.time() + 60, receipt_path=tmp_path / 'execution.json')
    assert receipt['status'] == 'returned'
    assert observed == [home / 'goals_1.sqlite']
