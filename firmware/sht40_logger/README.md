# SHT40 logger (ESP32)

An ESP32 reads an SHT40 temperature/humidity sensor over I²C and prints one reading per second
over USB serial. `scripts/sht40_logger.py` on the Mac reads that stream and writes
`data/env_logs/sht40_<date>.csv`; `phone_capture/ambient.py` then attaches the readings for each
cassette's run window to its analysis.

The Arduino sketch is not included in this repository. Any sketch works as long as it prints, at
115200 baud, one line per reading in the form

```
<millis>,<temperature °C>,<humidity %RH>,
```

(a line with just `<°C>,<%RH>` is also accepted). Wiring: SHT40 SDA/SCL to the ESP32's I²C pins,
VIN to 3V3, GND to GND.
