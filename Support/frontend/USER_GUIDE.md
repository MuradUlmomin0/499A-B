# PRIVATE SHIELD dashboard user guide

Use Live monitor to watch the simulated fleet and Evaluation to run saved intrusion-detection models on recorded inputs.

## Live monitor

The fleet panel shows the number of devices, how many are reporting normally, confirmed incidents today, and the last alert. During **Learning baseline**, a device needs at least four intervals containing readings. The timer shows the minimum warm-up time left.

Use **Traffic chart** to switch between reading count and largest message, measured every two seconds. The line is the learned limit for that device. An incident lists each crossed limit, possible causes, and the recovery steps. A burst of readings can come from retries or changed reporting settings. A large message can come from an update or a changed message format.

- **Monitoring** receives normal simulated readings and runs continuously while the server is open.
- **Demo mode** introduces an unexpected change after the learning period. The backend starts the next scenario after recovery. An operator handles approval and reconnect when required.
- **Presenter mode** uses a short warm-up and automatically demonstrates isolation and recovery on a noncritical device. The banner tracks the run from warm-up to recovery.

Switching modes starts a fresh fleet run. The action history records when a run ended before recovery. If the connection to the backend drops, a banner appears and the browser retries. Visible data may be stale until it reconnects.

## Devices and Settings

The inventory shows each device’s role and location, last reading, status, learned limits, and whether it is critical. Settings control the response for new incidents. **Monitor only** keeps accepting readings. **Ask before isolation** gives the decision to the operator. **Isolate automatically** leaves critical devices subject to approval. Settings are saved locally.

When a device is isolated, look at the cause and recovery steps. Wait for it to send normal readings, then select **Confirm fix and reconnect**. The device remains under a short recovery check until three normal intervals pass.

## Incidents

The table shows up to 100 recent confirmed alerts. Select a device in the table to see its action history or **Download incident report** as an HTML file. **Warning to alert** measures from the first recorded warning to confirmation. The action source indicates the local operator, the gateway, or Presenter mode.

## Evaluation

- **Automatic replay** streams 48 recorded examples through the saved model. Select **Reveal results** after the last record to see correct alerts, missed attacks, false alarms, and normal records accepted.
- **Compare models** runs two saved models on the same selected record. Choose example 7 to see the models disagree and reveal the recorded answer. **Try typical values** shows how the predictions respond to changes in selected measurements.
- **N-BaIoT results** opens the recorded-data calibration comparison. Expand the score charts, benchmark details, or daily alert estimate for more context. The estimate depends on how many normal records you check per day.

## Research / About

Find the research manuscript, previous experiments, packet replay, and known limits. The live rule uses two behaviors on one computer. The recorded calibration study lacked verified capture timing. The first packet clip includes three labeled starts that the volume rule missed.

**Glossary** and **Take the tour** are available from any page. For the presentation sequence, see the [quick start](QUICK_START.md).
