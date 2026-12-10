import asyncio
from dataclasses import asdict
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch

import psycopg
import requests

import generation_monitor as m


def row(status, age=5, model="model", job_type="txt2img", created_age=None):
    return {"status": status, "updated": 10000-age, "created": 10000-(created_age if created_age is not None else age),
            "model": model, "job_type": job_type}


class HealthTests(unittest.TestCase):
    def test_memory_incident_is_independent_of_other_models_and_retry_count(self):
        incident = dict(worker_key='host:cuda:0', model='Klein', attempts=3, job_id='job',
                        reason='available=51 required=73', first_blocked=9900, resolved=None)
        check = next(iter(m.admission_health([incident], 10000).values()))
        self.assertEqual(check.status, 'unhealthy')
        self.assertEqual(check.first_failure, 9900)
        self.assertIn('3 attempt(s)', check.reason)
        self.assertIn('100s', check.reason)
        self.assertEqual(m.image_health([row('completed', 1, 'SDXL')],10000).status, 'healthy')

    def test_fresh_video_heartbeat_with_broken_dependency_alerts(self):
        with patch.object(m, "request_json", return_value={"service": {
            "effective_state": "offline", "heartbeat_age_seconds": 0,
            "worker_message": "ComfyUI system_stats returned HTTP 500"}}):
            result = m.video_health("https://api.test")
        self.assertEqual(result.status, "unhealthy")
        self.assertIn("HTTP 500", result.reason)

    def test_stale_video_heartbeat_is_not_healthy(self):
        with patch.object(m, "request_json", return_value={"service": {
            "effective_state": "offline", "heartbeat_age_seconds": 500,
            "worker_message": "Ready for video jobs"}}):
            self.assertIn("stale", m.video_health("url").reason)

    def test_bad_or_missing_api_readiness_is_an_outage(self):
        for value in ({}, [], {"database": "unavailable"}):
            with patch.object(m, "request_json", return_value=value):
                self.assertEqual(m.api_health("url").status, "unhealthy")
        with patch.object(m, "request_json", side_effect=requests.Timeout()):
            self.assertEqual(m.api_health("url").status, "unhealthy")

    def test_website_error_page_with_200_is_not_healthy(self):
        response = Mock(text="Maintenance")
        with patch.object(m.requests, "get", return_value=response):
            self.assertEqual(m.website_health("url").status, "unhealthy")

    def test_idle_images_do_not_cause_false_outage(self):
        self.assertEqual(m.image_health([], 10000).status, "idle")

    def test_busy_queue_with_recent_completions_is_healthy(self):
        self.assertEqual(m.image_health([row("pending", 1000), row("completed", 5)], 10000).status, "healthy")

    def test_queue_that_stops_completing_images_alerts(self):
        result = m.image_health([row("pending", 601), row("processing", 10)], 10000)
        self.assertEqual(result.status, "unhealthy")
        self.assertIn("no successful completion", result.reason)

    def test_one_stuck_job_alerts_while_other_worker_finishes(self):
        result = m.image_health([row("processing", 901), row("completed", 5)], 10000)
        self.assertEqual(result.status, "unhealthy")
        self.assertIn("processing", result.reason)

    def test_failures_in_one_model_are_not_hidden_by_other_models(self):
        result = m.image_health([row("failed", x, "broken") for x in (1, 2, 3)] +
                                [row("completed", 1, "working")], 10000)
        self.assertEqual(result.status, "unhealthy")
        self.assertIn("broken/txt2img", result.reason)

    def test_old_or_isolated_failure_does_not_trigger_error_burst(self):
        self.assertEqual(m.image_health([row("failed", 601), row("failed", 3), row("completed", 1)], 10000).status, "healthy")

    def test_video_can_be_stuck_despite_fresh_heartbeat(self):
        check = m.Check("healthy", "ready")
        result = m.video_queue_health(check, [{"status":"processing", "started":100, "created":100}], 2000)
        self.assertEqual(result.status, "unhealthy")
        result = m.video_queue_health(check, [{"status":"pending", "created":100}], 300)
        self.assertEqual(result.status, "unhealthy")

    def test_database_failure_is_reported_without_inventing_image_recovery(self):
        with patch.object(m, "queue_snapshot", side_effect=psycopg.OperationalError()), \
                patch.object(m, "website_health", return_value=m.Check("healthy", "ok")), \
                patch.object(m, "api_health", return_value=m.Check("healthy", "ok")), \
                patch.object(m, "video_health", return_value=m.Check("healthy", "ok")):
            checks = m.collect_checks("dsn")
        self.assertEqual(checks["database"].status, "unhealthy")
        self.assertEqual(checks["images"].status, "unknown")


class IncidentTests(unittest.TestCase):
    def test_repeated_memory_deferrals_keep_original_incident_until_same_model_recovers(self):
        state = m.MonitorState()
        name = 'admission:host:cuda:0 / Klein'
        blocked = m.Check('unhealthy', 'Klein cannot load', first_failure=100)
        kind, message = state.observe(name, blocked, 161)
        self.assertEqual(kind, 'outage')
        self.assertIn('Klein', message)
        state.delivered(name, kind, 161)
        self.assertIsNone(state.observe(name, blocked, 191))
        self.assertEqual(state.incidents[name].failed_since, 100)
        state.observe('images', m.Check('healthy','SDXL completed',200), 201)
        self.assertTrue(state.incidents[name].alerted)
        self.assertIsNone(state.observe(name, m.Check('healthy','old result',99), 220))
        self.assertIsNone(state.observe(name, m.Check('healthy','Klein admitted',240), 250))
        self.assertEqual(state.observe(name, m.Check('healthy','Klein admitted',240), 280)[0], 'recovery')

    def test_general_and_video_alerts_recover_independently(self):
        state = m.MonitorState()
        for name in ("website", "api", "video"):
            self.assertIsNone(state.observe(name, m.Check("unhealthy", "failure"), 0))
            kind, message = state.observe(name, m.Check("unhealthy", "failure"), 60)
            self.assertEqual(kind, "outage")
            state.delivered(name, kind, 60)
        for name in ("website", "api", "video"):
            self.assertIsNone(state.observe(name, m.Check("healthy", "working"), 90))
            kind, message = state.observe(name, m.Check("healthy", "working"), 120)
            self.assertEqual(kind, "recovery")
            self.assertIn("BACK ONLINE", message)
            self.assertIn(m.LABELS[name], message)
            state.delivered(name, kind, 120)
        self.assertFalse(any(item.alerted for item in state.incidents.values()))

    def test_recovery_requires_two_consecutive_checks(self):
        state = m.MonitorState(incidents={"video":m.Incident(failed_since=0, alerted=True)})
        for stamp, status in ((90,"healthy"),(120,"unhealthy"),(150,"healthy")):
            self.assertIsNone(state.observe("video", m.Check(status,"state"), stamp))
        self.assertEqual(state.observe("video", m.Check("healthy", "ready"), 180)[0], "recovery")

    def test_failure_send_retry_and_reminder_do_not_lose_episode(self):
        state = m.MonitorState()
        state.observe("api", m.Check("unhealthy", "timeout"), 0)
        self.assertEqual(state.observe("api", m.Check("unhealthy", "timeout"), 60)[0], "outage")
        self.assertEqual(state.observe("api", m.Check("unhealthy", "timeout"), 90)[0], "outage")
        state.delivered("api", "outage", 90)
        self.assertIsNone(state.observe("api", m.Check("unhealthy", "timeout"), 120))
        self.assertEqual(state.observe("api", m.Check("unhealthy", "timeout"), 1890)[0], "outage")

    def test_image_recovery_needs_success_since_incident_not_just_idle(self):
        state = m.MonitorState(incidents={"images":m.Incident(failed_since=100, alerted=True)})
        for status in ("idle", "unknown"):
            for stamp in (150, 180):
                self.assertIsNone(state.observe("images", m.Check(status,"quiet"), stamp))
        for stamp in (200, 230):
            self.assertIsNone(state.observe("images", m.Check("healthy","old result",90), stamp))
        self.assertIsNone(state.observe("images", m.Check("healthy","new result",250), 260))
        self.assertEqual(state.observe("images", m.Check("healthy","new result",250), 290)[0], "recovery")

    def test_maintenance_pauses_reminders_but_preserves_recovery_notification(self):
        state = m.MonitorState(incidents={"video":m.Incident(failed_since=0, alerted=True)})
        state.observe("video", m.Check("paused", "maintenance"), 100)
        kind, _ = state.observe("video", m.Check("paused", "maintenance"), 130)
        self.assertEqual(kind, "paused")
        state.delivered("video", kind, 130)
        self.assertIsNone(state.observe("video", m.Check("paused", "maintenance"), 160))
        self.assertIsNone(state.observe("video", m.Check("healthy", "ready"), 190))
        self.assertEqual(state.observe("video", m.Check("healthy", "ready"), 220)[0], "recovery")

    def test_state_survives_bot_restart_without_duplicate_outage_alert(self):
        state = m.MonitorState(True, {"api":m.Incident(failed_since=0, alerted=True, last_alert_at=90)})
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"state.json"
            m.save_state(path, state)
            restored = m.load_state(path)
            self.assertEqual(asdict(state), asdict(restored))
            self.assertIsNone(restored.observe("api", m.Check("unhealthy", "timeout"), 120))


class BotTests(unittest.IsolatedAsyncioTestCase):
    async def test_model_memory_alert_and_recovery_use_existing_operator_dm_route(self):
        name = 'admission:host:cuda:0 / Klein'
        bot = Mock(wait_until_ready=AsyncMock(), fetch_user=AsyncMock())
        bot.is_closed.side_effect = [False]*4+[True]
        recipient = SimpleNamespace(send=AsyncMock())
        bot.fetch_user.return_value = recipient
        fake_discord = SimpleNamespace(AllowedMentions=SimpleNamespace(none=lambda: 'none'), HTTPException=RuntimeError)
        checks = [{name:m.Check('unhealthy','Klein blocked',first_failure=0)},
                  {name:m.Check('unhealthy','Klein still blocked',first_failure=0)},
                  {name:m.Check('healthy','Klein admitted',last_success=100)},
                  {name:m.Check('healthy','Klein admitted',last_success=100)}]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'state.json'
            m.save_state(path,m.MonitorState(initialized=True))
            with patch.dict(sys.modules, {'discord':fake_discord}), \
                 patch.object(m,'collect_checks',side_effect=checks), \
                 patch.object(m,'time',SimpleNamespace(time=Mock(side_effect=[60,90,120,150]))), \
                 patch.object(m.asyncio,'sleep',new_callable=AsyncMock):
                await m.run_bot_monitor(bot,'existing-dsn',state_path=path)
        bot.fetch_user.assert_awaited_once_with(143845908830748672)
        messages = [call.args[0] for call in recipient.send.await_args_list]
        self.assertEqual(len(messages),2)
        self.assertIn('Klein',messages[0])
        self.assertIn('PROBLEM DETECTED',messages[0])
        self.assertIn('BACK ONLINE',messages[1])

    async def test_existing_bot_sends_enabled_outage_and_recovery_to_operator(self):
        bot = Mock(wait_until_ready=AsyncMock(), fetch_user=AsyncMock())
        bot.is_closed.side_effect = [False]*4+[True]
        recipient = SimpleNamespace(send=AsyncMock())
        bot.fetch_user.return_value = recipient
        fake_discord = SimpleNamespace(AllowedMentions=SimpleNamespace(none=lambda: "none"), HTTPException=RuntimeError)
        checks = [{"video":m.Check(status,"worker status")} for status in ("unhealthy","unhealthy","healthy","healthy")]
        with tempfile.TemporaryDirectory() as directory, \
                patch.dict(sys.modules, {"discord":fake_discord}), \
                patch.object(m, "collect_checks", side_effect=checks), \
                patch.object(m, "time", SimpleNamespace(time=Mock(side_effect=[0,60,90,120]))), \
                patch.object(m.asyncio, "sleep", new_callable=AsyncMock):
            await m.run_bot_monitor(bot, "existing-dsn", state_path=Path(directory)/"state.json")
        bot.fetch_user.assert_awaited_once_with(143845908830748672)
        messages = [call.args[0] for call in recipient.send.await_args_list]
        self.assertEqual(len(messages), 3)
        self.assertIn("monitoring enabled", messages[0])
        self.assertIn("PROBLEM DETECTED", messages[1])
        self.assertIn("BACK ONLINE", messages[2])


class InstallerTests(unittest.TestCase):
    def test_patch_preserves_existing_bot_code_and_is_idempotent(self):
        spec = importlib.util.spec_from_file_location("monitor_installer", Path(__file__).resolve().parents[1]/"ops/video-alerts/install_bot_monitor.py")
        installer = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(installer)
        source = (Path(__file__).resolve().parents[1]/"discord_bot.py").read_text()
        updated = installer.patch_bot(source)
        compile(updated, "index.py", "exec")
        self.assertEqual(installer.patch_bot(updated), updated)
        self.assertIn("run_bot_monitor(self, DSN)", updated)
        self.assertIn("async def get_info", updated)
        self.assertIn("async def givecredits", updated)


if __name__ == "__main__":
    unittest.main()
