# AISLE Studio workflow controls

This guide describes the local control service behind [ADR 0003](../../adr/0003-guided-workflow-agent-panel-and-dynamic-control.md). The UI and control clients share the same Studio workspace. Keep the owner-only socket descriptors and capability tokens private.

## Discover the tools

| Client | How to list the workflow |
| --- | --- |
| MCP over stdio | Send `tools/list`. Pass the returned `nextCursor` as `params.cursor` until the response omits it. |
| Studio socket | Call `shell.list_tools` with `{}`. Filter by `page` or set `additional_only` to `true` to inspect the second page. |
| Local CLI | Use `aisle-studio --ctl list --all`. Add `--names` for names only. |

The current pagination contract uses the opaque cursor `aisle-workflow-v1`. The first page contains 49 tools and the second adds 25. Discover names and schemas at runtime. A socket name such as `run.start_batch` becomes `run_start_batch` over MCP. The socket catalog exposes both `name` and `wire_name`.

The public catalog includes the 58 distinct names in the ADR workflow table, five Studio helpers and eleven host-managed robot tools. The helpers are `shell.list_tools`, `scene.resolve_preview`, `task.save`, `task.delete` and `evidence.distill_dora_skill`. Twelve lower-level robot session, claim, submission and stop-query operations remain available to the internal dispatcher for compatibility. Hiding them from discovery is independent of authorization.

## Navigate and edit

Read `shell.get_workflow_state` for `active_page`, `active_sub_mode`, `mission_recipe` and `state_revs`. Use the revision of the target page for `expected_state_rev` on draft mutations. A manual UI change can advance that revision. After a conflict, read the state again and review the intended change against it.

| Page | Canonical views for `shell.navigate` |
| --- | --- |
| `aisle_robot` | `robot_mode`, `joint_mode`, `cameras_mode`, `hardware_mode` |
| `aisle_scene` | `composer_mode`, `asset_mode`, `conditions_mode` |
| `aisle_task` | `scene_binding`, `controller`, `skills` |
| `aisle_run` | `live`, `dora_factory`, `batch` |
| `aisle_evidence` | `trial_mode`, `ev_mode`, `evaluation_mode`, `device_mode`, `qa_signoff_mode` |

Under Preview First, a staged `scene.patch` returns `preview_staged`. Pass its `tx_id`, the current scene revision and a boolean `commit` to `scene.resolve_preview`. Discarding a patch leaves its prospective asset revisions unpublished. A changed base revision requires a fresh preview.

## Prepare, run and stop

1. Call `task.prepare_controller` with the instruction and provider. `prepare_requested` acknowledges the request. Poll `task.get_state` for completion and check `last_prepare_error` and the prepared revision. The reference provider is the default. A pinned skill carries its original provider and package identity.
2. Start a single run with `run.start_simulation`. Poll `run.get_state` for activity and `evidence.get_state` for the trial. A launch receipt has no measured verdict.
3. For a local batch, set `config_patch` on `run.configure_experiment`, check `run.preview_batch_layouts` and submit `run.start_batch`. An explicit trial count must match the seed list. Use the returned trial `id` for `run.cancel_trial` or `run.retry_trial`. Retry returns a new `id` and the original `parent_id`. Both attempts remain in the archive. If Studio exits before a local batch finishes, the next session marks unfinished rows as interrupted and cancelled. Use Retry to run them again. A batch owned by another live instance remains under that instance’s control.
4. A `shell.stop_all` response with `stop_requested` means cancellation is in progress. Wait for `sim_running` and `batch_running` to clear and inspect the affected rows. Stop All also latches the software stop for the configured robot service. It cannot certify a physical stop.

The Batch editor and control service share seed lists, recording switches and per-repetition overrides. A partially typed invalid value sets `experiment_error` and blocks preview and launch until corrected. Saving the form or calling `run.configure_experiment` persists the active local settings. A retry adds a new row with the original seed and repetition number.

In `run.get_state`, `progress` reflects the active simulation. The `fps` field measures recent viewport updates when enough samples are available. The separate `target_fps` field describes the requested cadence. A null measurement means unavailable. Registered worker names come from the same registry as the UI. Remote compatibility and free slots require an actual worker probe.

## Inspect a result

- `evidence.inspect_trial` selects a trial. For a standalone recording, `evidence.seek_replay` accepts exactly one of `tick`, `time_s` or `event` with value `failure`. The returned frame index starts at zero. The UI counter starts at one. A request between recorded ticks resolves to the first available frame at or after the requested physics tick. An absent event or clock cannot supply a time.
- Read `replay.available_cameras` before calling `evidence.set_replay_camera`. The GPU viewpoints `operator`, `topdown`, `side` and `head` render recorded poses. They do not establish that physical cameras captured RGB. Missing measurements are represented by null.
- `evidence.propose_variant` stores a draft. `evidence.run_variant` requires a measured Nexus parent with its original controller. Supported patch fields are `seed`, `pose_edits`, `parameters` and `record_cameras`. Compare only after the derived job completes. `evidence.compare_trials` verifies the parent and result hashes.
- `evidence.export_episode` retains the task and provenance under `meta/`. Check `meta/aisle.json` for `camera_source`. Encoded camera frames, a GPU replay and a trial with no recording are distinct cases.
- Distilling an eligible Nano transfer creates an unverified draft. The source trial's result belongs to that trial. Independently evaluate the new skill before pinning it. Re-select and prepare an older pin if its recorded package digest predates inclusion of the L2 plan.

## Audit and approval

The owner-only `agent-audit.jsonl` records command identity, policy, outcome and revisions. Audited workflow dispatches include SHA-256 digests of sorted JSON arguments and page snapshots before and after dispatch. A snapshot at dispatch does not contain the future simulation outcome. Match `tx_id` to the launch event in the trial's `agent-history.jsonl` and inspect the completed result. Approval requests, decisions and the authorized call can be linked by `approval_id`.

Opening a preflight or sign-off view takes no action on a device or release. A device preflight requires a successful G1 standing trial, a specific interface and DDS domain, operator approval and a matching read-only observation receipt. Local replay alone cannot qualify hardware. Qualification decisions retain their separate human gate.
