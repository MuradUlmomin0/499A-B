# PRIVATE SHIELD quick start

From the project folder, run:

```bash
shield_env/bin/python -m Support.frontend.dashboard
```

Open [the dashboard](http://127.0.0.1:8502/). The server starts monitoring six simulated devices as soon as it runs.

## Two-minute faculty demo

For a screen recording, capture each part separately and trim the waits. For a live demo, follow the status changes on screen.

| Time in video | Screen | Talking point |
|---|---|---|
| 0:00–0:18 | **Research / About** and the manuscript | We studied whether alert thresholds transfer to a device held out from training. |
| 0:18–0:40 | **Evaluation → N-BaIoT results** | In one offline follow-up, the average false-alarm rate went from 49.98% to 0.88%. The new rate ranged from 0.27% to 1.53% across 20 splits. |
| 0:40–1:05 | **Evaluation → Automatic replay → Reveal results** | The saved FedAvg model classified 48 recorded inputs before the answers were revealed. |
| 1:05–1:38 | **Live monitor → Presenter mode** | The gateway learns normal timing and size. Point to the observed value and limit when an incident appears. Show isolation and the staged reconnect. |
| 1:38–2:00 | **Incidents** and **Devices** | Open the saved timeline. Show which devices require approval and where to download a report. |

Select **Monitoring** when you finish. See the [user guide](USER_GUIDE.md) for controls and the [project README](../../README.md) for commands and research results.
