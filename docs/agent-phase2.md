# Agent phase 2 — 0.6.0+18

## Delivered / boundary
- This is a goal/checkpoint controller over the **existing** `RunManager` `model` runner, not a new policy model or a second device driver.
- Select a task -> **save goal (no execution)**. The task panel shows the saved goal, current step/run ID, actual receipt and failure reason. Saved parseable workflows may be loaded as paused goals.
- A fresh, explicit confirmation with an idempotency request ID is required for every bounded attempt and next checkpoint. Opening the app, reading status, loading history, restoring a service, loading a workflow and timer ticks do not dispatch input.
- Only registry READY/PARTIAL tasks are admitted, except explicitly excluded tasks (Hunt, DemonEncounter, purchases, GlobalGame). At deployment the admitted IDs were AreaBoss, KekkaiUtilize and RyouToppa. This means an existing runner entry point, **not** proof that the task will succeed. DailyTrifles/WeeklyTrifles/CollectiveMissions currently lack the required registry evidence, so the daily draft is visibly blocked instead of pretending to be supported.
- Completion requires `stats.task_completed == true` and a non-error terminal receipt. A normal process exit without this evidence is **needs_verification**, never task completion. Only a proven completed step advances the index; the next step stays paused.
- User-stop while running is **pausing** until the existing worker exits. Budget exhaustion is not completion. Receipt-unknown, timeouts, missing records and service restarts cannot automatically retry or overwrite the goal.
- Safe manual continuation means a new bounded attempt from the current game state; exact action-level continuation / unknown-receipt reconciliation and autonomous recovery teaching remain unsupported. Failed attempts require user review/new goal; unknown outcomes require reconciliation work, not a new click.
- The CfC realm-raid loop remains a **separate specialized loop**. It is not presented as the goal agent. Its status separates desired and actual process state, requires fresh matching PID/pause acknowledgement, and marks historical page data stale. A paused heartbeat never makes an old screenshot current.
- An OS-backed tomoe1 lease is shared by the existing model runner and cfc_play. It is held until the worker actually exits. Known orphaned workers block new admission. Process-inspection failures are unknown/fail-closed, not 'stopped'.
- Legacy unconfirmed task/skill/chat execution paths are denied; legacy automatic recovery monitoring and timed dispatch are disabled. Chat history is quoted as data through grounded chat, never replayed as execution. Old conversation records remain preserved and labelled historical.
- The existing `schedules.json` remains byte-for-byte unchanged with enabled=false. No Hunt/DemonEncounter/cfc_dailies respawn, no tomoe2 control, no changes to live.py or vision/OCR.

## APIs
- `GET /tomoe-ai/loop`: state/desired/actual, stale heartbeat, current page (null if unknown), last observed page, pause acknowledgement, process error.
- `GET /tomoe-ai/goals/catalog`: explicit support verdict/reason.
- `GET /tomoe-ai/goals/current`: goal receipt plus known device-process occupancy; no execution.
- `POST /tomoe-ai/goals/prepare`: explicit steps + max_actions + optional text; no execution.
- `POST /tomoe-ai/goals/{id}/pause`: request pause and wait for worker receipt.
- `POST /tomoe-ai/goals/{id}/resume`: requires confirm_execution=true and unique request_id. **Do not call while the user has paused the game.**

## Tests / build
- Backend: `F:\tomoe-ai\.stackvenv-313\Scripts\python.exe F:\tomoe-ai\server\test_agent_phase2.py` — 30 offline/mock tests; no ADB, network or game worker.
- Legacy loop test entrypoint imports the truthful freshness/lease regressions.
- Frontend: `flutter test` — 16 tests; includes API fixtures and GoalPanel mock tests (cancelled execution, pausing/offline, no automatic resume).
- `flutter analyze lib/api.dart lib/goal_panel.dart lib/main.dart lib/plans.dart lib/boot.dart` — no issues.
- `C:\Users\12296\flutter3475` is the existing ASCII junction to Flutter 3.47.5. `flutter build windows --release` builds 0.6.0+18. Only release exe, dlls and data are merged into F:\tomoe-bot; user state/history is not deleted.

## Rollback
Source and old release backup:
`C:\Users\12296\AppData\Local\Temp\wq_switch\phase2_backup_20261121-213029`
- Contains original source tree under tomoe-ai / tomoe-bot, deploy manifest and protected-file SHA256 baseline.
- `release_0.5.9` contains the previous exe, DLLs and data. Do not restore or clear user state/history when rolling back the package.
- Keep game control paused and do not enable timers during rollback. Stop only the control service while restoring source, then restart it with pythonw/hidden launch.

## Next stage
1. Add task-specific evidence adapters (read existing receipts/screenshots; no new perception model), so completed/blocked outcomes can be proved for each admitted task.
2. Add read-only unknown-receipt reconciliation with explicit human review before any retry.
3. After separate game-execution authorization, run one bounded admitted-task acceptance test, then validate a two-step saved workflow. This development phase intentionally did not run the game.
4. Only then consider broader planner autonomy or skill recovery execution. No claim of a general autonomous agent is made here.
