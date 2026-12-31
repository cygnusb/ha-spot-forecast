# Configuration

## Installation

Spot Forecast is in the catalog of the Home Assistant Marketplace (Settings →
Marketplace). Before Home Assistant 2026.11 the same catalog is in HACS; the
steps are the same, and the link below opens HACS there.

1. In the Marketplace, search for **Spot Forecast**, or
   [open it directly](https://my.home-assistant.io/redirect/hacs_repository/?owner=cygnusb&repository=ha-spot-forecast&category=integration).
2. Install **Spot Forecast**. Restart Home Assistant if the Marketplace asks for
   it (with HACS, always restart).
3. If the setup did not open by itself: Settings → Devices & services →
   *Add integration* → **Spot Forecast**, or
   [start the setup directly](https://my.home-assistant.io/redirect/config_flow_start/?domain=spot_forecast).

Requirements: Home Assistant 2024.11 or newer, and the `recorder`
integration (on by default), which holds the long-term statistics. The only
Python requirement is `numpy`, which a default Home Assistant install already
has.

## Setup

The setup has one step: the **bidding zone**:

| Zone | Country | Default VAT |
|---|---|---|
| DE-LU | Germany and Luxembourg | 19 % |
| NL | Netherlands | 21 % |
| DK1 | Denmark West (Jutland, Funen) | 25 % |
| DK2 | Denmark East (Zealand, Bornholm) | 25 % |
| NO2 | Southern Norway | 25 % |
| BE | Belgium | 6 % |
| CH | Switzerland | 8.1 % |

Each zone can be set up once; several zones run side by side, each with its own
model, entities (`sensor.spot_forecast_nl_price`, …) and statistics. A DK1, DK2
or BE entry also reads the DE-LU prices and blends its forecast with the DE-LU
model inside its own model file (see [how the model works](model.md#dk1-and-dk2-blended-with-de-lu));
it needs no DE-LU entry, and a DE-LU entry next to it does not change it. A CH
entry reads the DE-LU prices too, but has [its own model
only](model.md#ch-own-model-with-de-lu-inputs). An
NO2 entry also fetches the recent precipitation and temperature of its hydro
points (see [how the model works](model.md#no2-hydro-features)). Prices and
forecasts are in EUR for every zone, NO2 and CH included.

The integration ships with a trained model and its backfill file, so it works
right after setup and without access to GitHub.

## Options

*Configure* on the integration opens the options.

| Option | Default | Range | What it does |
|---|---|---|---|
| Grid fees and taxes | 0 | 0–1 EUR/kWh, to 0.0001 | Gross amount per kWh, VAT included, added for the [total-price sensor](entities.md#total-price) and the "incl. fees" view of the [forecast card](cards.md#forecast-card). 0 means no total-price sensor. |
| VAT on the market price | the zone's (19 % DE-LU, 21 % NL, 25 % DK1, DK2 and NO2, 6 % BE, 8.1 % CH) | 0–30 %, in steps of 0.1 | Value-added tax charged on the exchange price for the total price. |
| Peak price threshold | the model's, 21.2 ct/kWh | 0–100 ct/kWh | Wholesale price at or above which an hour counts as a price peak, for the [peak-risk sensor](entities.md#peak-risk). |
| Backfill window (days) | 60 | 0–180 | How many past days of forecasts are reconstructed on first start, so the look-back card and the calibration have history. 0 turns the backfill off. |
| Update models automatically | on | | Check for a newer model for the zone after setup and once a day between 03:00 and 06:00, and download it if it passes its checks. Off stops further downloads; a model downloaded before stays in use (see [model updates](model.md#model-updates)). |
| Fallback price sensor | none | a sensor | Prices from another integration, for when Energy-Charts and SMARD both lack them (see [fallback price sensor](#fallback-price-sensor)). Not offered for DK1, DK2, BE and CH, which also need DE-LU's prices. |

The default peak threshold is the 97th percentile of hourly prices in the
model's last training year. As long as you leave it at that value, it follows
the model: a newer model brings its own threshold. Once you set another value,
yours is kept.

All other prices are the bare exchange price, without grid fees, taxes or
supplier margin. The surcharge is one fixed amount per kWh: enter what you pay
on top of the exchange price, value-added tax included. VAT is also charged on
the exchange price itself, so the total price is

```text
total price = exchange price × (1 + VAT / 100) + grid fees and taxes
```

The default VAT is the usual rate in the zone: Germany's 19 % for DE-LU, the
Netherlands' 21 % for NL, Denmark's 25 % for DK1 and DK2, Norway's 25 % for NO2,
Switzerland's 8.1 % for CH and, for BE, the 6 % Belgian households pay on electricity
(on a business contract, enter your own rate). Luxembourg, the other half of DE-LU, charges a
different rate on electricity: enter the one on your bill. An entry without the
option set always uses its zone's default. A
negative exchange price lowers the total by its amount plus VAT. The
statistics, the look-back, the error figures and the peak-risk and
negative-price sensors stay on the exchange price, so they keep comparing like
with like. A consumer such as [Smart Battery Pilot](smart-battery-pilot.md) can
read either sensor; with the total-price sensor, set its own offset to 0 so the
fees do not count twice.

## First start and the backfill

On the first start the integration:

1. fetches the known prices and the weather forecast and makes the first
   forecast;
2. imports the bundled backfill: out-of-sample forecasts, made in training by
   models that had not seen those days, for target days before the model's
   training cutoff;
3. recomputes the days from the training cutoff to today on the device, from
   archived weather forecasts (Open-Meteo previous runs) and Energy-Charts
   prices, with pauses between requests.

From these it writes the long-term statistics for the
[look-back card](cards.md#look-back-card) and calibrates the peak-risk and
low-price bands. `sensor.spot_forecast_de_lu_backfill_status` shows the
progress (`pending`, `running`, `done`, `failed`) and how many days were
imported or recomputed. A backfill that stops on a source error is retried
later.

Widening the backfill window later adds the missing days on the next start.

## Schedule

A forecast run happens:

* once Home Assistant has started (until then the stored prices and forecast are
  shown), and whenever the entry is reloaded;
* after each new ECMWF run becomes available on Open-Meteo, four times a day;
* from 13:00 (Europe/Berlin) every 15 minutes until tomorrow's auction prices
  are published, at the latest until 16:00, then with the new anchor day;
* just after midnight, when the day rolls over.

That is about 6 to 8 runs a day, each with one request to Energy-Charts and
two to Open-Meteo.

While Energy-Charts fails, the prices come straight from
[SMARD](https://www.smard.de/), the publisher of the same data: an index and
one small file per week, about eight requests per run. Nothing needs to be
set up for this, and the next run asks Energy-Charts first again.

When Energy-Charts answers but lacks some prices, SMARD fills the gaps. Prices
for tomorrow count as missing once a part of them is there, or from 14:00 on.

## When a source fails

Prices fail only when both Energy-Charts and SMARD do, and the [fallback price
sensor](#fallback-price-sensor), if you set one, cannot be used. A failed run keeps the
last forecast. `stale: true` on the price sensor
and its `issued_at` show that it is old. A failed run is tried again 20 minutes
later; each further failure in a row doubles the wait, up to 3 hours, and a
regular run that comes sooner always happens. Only the first failure of an
outage is logged as a warning (once more after a restart, which clears the
log), the retries at debug level, and the first success after it at info level. After 36 hours without a successful
run the forecast part is dropped and only the known prices remain, so an old
forecast never looks like a fresh one.

When no run has succeeded for more than 7 hours, a notice under
**Settings > Repairs** names the last error and the source that failed. It
disappears after the next successful run. For automations, use the `stale`
attribute of the price sensor.

## Fallback price sensor

If you already have the day-ahead prices in Home Assistant, from Nordpool or
your energy supplier, name that sensor in the options as a last resort. It is
used only when Energy-Charts and SMARD both fail, or both lack prices for today
or tomorrow that are due. It never replaces their prices, and theirs replace the
sensor's, in the statistics too, as soon as they are available.

The sensor needs an attribute with a list of times and prices. Names do not matter: each
number in the list is compared with the prices of Energy-Charts or SMARD, and the one that
matches is used. This is the

- **bare exchange price**, without VAT, fees or markups,
- in EUR/kWh,
- with a start time that has a UTC offset, in steps of up to an hour.

Today's and tomorrow's prices can be in one list, or in two attributes whose names differ only
in `today` and `tomorrow`, such as `raw_today` and `raw_tomorrow` of the custom Nordpool
integration. The list must hold published prices, not predictions. While Energy-Charts and SMARD
both fail, tomorrow's are used from 13:00 local time on, when they are published.

The tests cover the lists of the Nordpool, ENTSO-e, EPEX Spot, Energi Data Service, GE-Spot,
Zonneplan and Frank Energie custom integrations.

The options show the sensors that have a price per kWh as their unit and a list with times in
their attributes, or all sensors if there are none. Only the one you choose is compared. That
is done beforehand: when you save the options, and again on every run while there
are prices of Energy-Charts or SMARD for the sensor's days. At least 12 hours are compared, and
all of them must agree within 0.001 EUR/kWh; if not, the options show an error, or the log a
warning. In an outage the last comparison counts, however long it takes: a sensor that matched
is used, one that did not, or was never compared, is not.

A sensor that has its prices only with VAT and fees, or in another unit, can be converted with a
[template sensor](https://www.home-assistant.io/integrations/template/). This
example is for a sensor with a `prices` list of `from` and `price`, where the price includes
21 % VAT and a markup of 0.02 EUR/kWh before VAT:

```yaml
template:
  - sensor:
      - name: Bare day-ahead price
        unique_id: bare_day_ahead_price
        unit_of_measurement: EUR/kWh
        availability: "{{ has_value('sensor.my_supplier') }}"
        state: "{{ (states('sensor.my_supplier') | float / 1.21 - 0.02) | round(5) }}"
        attributes:
          prices: >
            {% set ns = namespace(out=[]) %}
            {% for p in state_attr('sensor.my_supplier', 'prices') or [] %}
              {% set ns.out = ns.out + [{
                'start': (p.from | as_datetime | as_local).isoformat(),
                'price': (p.price / 1.21 - 0.02) | round(5)}] %}
            {% endfor %}
            {{ ns.out }}
```

## Troubleshooting

*Download diagnostics* in the ⋮ menu of the integration entry dumps the active model (version,
source, training cutoff), the run state, the ledger sizes, the backfill state
and the recent accuracy. Attach it to an
[issue](https://github.com/cygnusb/ha-spot-forecast/issues).

For more detail, turn on debug logging (⋮ menu of the integration entry →
*Enable debug logging*, or in `configuration.yaml`):

```yaml
logger:
  logs:
    custom_components.spot_forecast: debug
```

A repairs issue appears when the active model was trained on data more than
60 days old. Turn on automatic model updates, or update the integration.
