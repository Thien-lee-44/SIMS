# Building profiles for Vietnam

These two building designs give the demo an office and a training centre.
The floor plans are proposals for review. They do not copy a surveyed building.
The one-room and three-floor examples remain useful for checking the tools.

## Floor plans and equipment

| Design | Floor plan and use | Rooms in the model |
|---|---|---|
| [Ho Chi Minh City public office](../../simulation/ho_chi_minh_city_public_office/building.json) | Two floors of 24 m × 14 m, 672 m² in total. The ground floor has a public entrance, waiting room, permit office and service desk. The upper floor has work, meeting and records rooms. A hall on each floor separates rooms from the technical and service spaces. The stairs line up across floors. | Six rooms, 266 m². The public air handler serves the three public rooms. The staff air handler serves the three upper rooms. |
| [Da Nang training centre](../../simulation/da_nang_training_centre/building.json) | Two floors of 22 m × 16 m, 704 m² in total. The ground floor has a large teaching room, a smaller classroom and a student help room. Upstairs are the computer room, teacher office and training office. The halls lead to aligned stairs and separate technical spaces. | Six rooms, 335 m². A teaching session and a computer class have different heat loads. The training air handler serves teaching and staff rooms across both floors. The student help room and the computer room each have a separate air handler. |

Each plan uses two floors to separate public or student traffic from staff
or computer work. It has a direct entry, a side exit and doors between the
halls and the rooms. The office groups its six cooled rooms by floor. In the training centre,
the training air handler supplies the training room and small classroom on
the ground floor and the teacher office and training office upstairs.
The student help room has a separate handler downstairs, and the computer
room has a separate handler upstairs. The rated supply flows for these
three units are 1.01, 0.21 and 0.42 kg/s, respectively. These choices do not
set a simulator size limit. Halls, stairs, service rooms and power panels
provide map context; they do not return model readings.

The office has a 3.0 m clear height and a 3.4 m floor rise. The training
centre has a 3.2 m clear height and a 3.6 m rise. Both use 0.20 m slabs and
3 m halls. Dimensions, door widths, room uses and equipment placements are
proposed inputs. Review access and exits using [QCVN 06:2022/BXD and
Amendment 1:2023][fire]. The map does not certify access, exits or fire safety.
The [national access regulation][access] is a separate design reference.

## Weather and room loads

The demo profiles represent the same kind of afternoon use in two locations.
Weather comes from [Climate.OneBuilding][weather]. Each value is the median
of dry-bulb temperature from column 7 in the named EPW file. Skip the first
eight header lines and rows with a dry-bulb value of 99.9 °C, the missing
value marker. Select rows whose EPW Hour field is 14, 15 or 16. Both
files use UTC+07:00 and a Minute field of 30; keep the original time
fields when tracing a row. Use all days of the stated month to describe
a weather window, not a work or teaching schedule.

| Profile | Weather file and station | Sample | Outdoor input |
|---|---|---|---|
| Public office | [Tan Son Nhat TMYx 2009–2023][office-weather], station 489000 | April, 90 values, 26–37 °C | 34 °C / 307.15 K |
| Training centre | [Da Nang TMYx 2009–2023][training-weather], station 488550 | May, 93 values, 28–38 °C | 32.5 °C / 305.65 K |

EPW checksums, taken on the extracted files before reading the rows:

- Tan Son Nhat: `16dff0f3f258b572f1ff4a0f7d7304abe2cee1753d1560e9051f2e28e27ed12d`
- Da Nang: `0490fa29c91c22cdb7b202a377023f887b00c25edff5ff54ab0823cb653e2cb6`

[QCVN 02:2022/BXD][climate-rule], Appendix A, is the Vietnamese reference
for station location and climate design data. A typical-year file is not
a reading from the trial building or a design extreme. The model holds
the selected outdoor temperature and each room's heat gain fixed for the
full run. It does not read the EPW file at runtime. For a later comparison,
use the lower and upper quartiles from the same weather rows: 33 and
35 °C for the public office and 31 and 34 °C for the training centre.
These are the 25th and 75th percentiles, found by taking the rank between
the first and last sorted values and interpolating between rows if needed.
For each comparison, change only the outdoor temperature in a working copy.
Use that copy for the normal and fault runs and keep the supply flow and
room loads unchanged. These conditions sit outside the eight demo entries. Stored timestamps are
UTC; the date and time used for the design review are read in
`Asia/Ho_Chi_Minh`.

| Proposed model input | Value and reason |
|---|---|
| People, lights and equipment | See the room table below. Heat gain is people × 75 W plus room area × (6 W/m² for lights + equipment load). This models sensible heat only. Counts describe the chosen use, not a measured head count or a maximum permitted capacity. |
| Room volume and heat | Floor area × clear height. Use 20,000 J/(m²·K) of effective room heat capacity and 2 W/(m²·K) of heat transfer to outdoors, each multiplied by room area. These are simple model inputs for review, not measured wall properties. No heat link between rooms is assumed in this first data set. |
| Room and supply temperature | Start at 25 °C and use 15 °C supply air in normal operation. These are proposed model settings, not a comfort finding or a requirement for every room. |
| Supply air | Divide estimated heat gain at 25 °C by the heat carried by one kg/s of supply air: `(room heat + room heat transfer × (outside − 25)) / (1006 × (25 − 15))`. Round up to 0.01 kg/s. Add the outlet flows to get the handler flow. This is total supply air, not minimum outdoor air. |

The model uses one supply outlet per heated or cooled room. Each air handler has a fan and a cooling coil. The outlets that it serves
can be on different floors. There is no claim
that this setup represents a split air conditioner or a specific product.
Use [TCVN 5687:2024][air] to review ventilation and design assumptions by
room use. The standard's public listing identifies its scope; match the
actual clause before using a design value from it. The entries above are
proposals, not values copied from the standard. The model does not measure
humidity, smoke or electrical power.

| Room | People | Equipment (W/m²) | Heat (W) | Supply air (kg/s) |
|---|---:|---:|---:|---:|
| Public waiting room | 14 | 2 | 1410 | 0.23 |
| Permit office | 8 | 6 | 1080 | 0.18 |
| Public service desk | 7 | 6 | 1101 | 0.20 |
| Staff office | 13 | 8 | 1675 | 0.26 |
| Meeting room | 10 | 4 | 1100 | 0.18 |
| Records room | 4 | 4 | 780 | 0.17 |
| Training room | 26 | 3 | 2598 | 0.37 |
| Small classroom | 15 | 3 | 1449 | 0.20 |
| Student help room | 8 | 5 | 1216 | 0.21 |
| Computer room | 19 | 20 | 3141 | 0.42 |
| Teacher office | 8 | 8 | 1188 | 0.19 |
| Training office | 9 | 7 | 1494 | 0.25 |

## Eight demo entries

Each folder has a building design and four schedules in the same format as
the current office example. The schedule folder identifies the building.
All entries start from their own building's declared inputs and run 7,200
simulated seconds in steps of 300. Fault entries change a control at 1,800 s
and restore it at 5,400 s. These are scenario inputs, not limits from a
standard. For each selected point, plan readings at 1,800 s, 2,100 s and
5,700 s. The recorder saves the frame at 1,800 s before the next advance.
Use the same three times in the normal case for comparison. Confirm the
actual readings and applied changes in the run before exporting reports.

| Entry | Public office: target and points | Training centre: target and points |
|---|---|---|
| `normal_operation.json` | No control change. Read temperatures and airflow for the permit office, waiting room, service desk and staff office. | No control change. Read temperatures and airflow for the training room, teacher office, student help room and computer room. |
| `weak_supply_fan.json` | `public_air_handler_fan`. Read permit and waiting room airflow and temperature. Staff office is the comparison room. | `training_air_handler_fan`. Read airflow and temperature in the training room and teacher office. Use the student help room and computer room as comparison rooms on the same two floors. |
| `reduced_cooling.json` | `public_air_handler_coil`. Read permit office and service desk temperature and airflow. | `computer_room_air_handler_coil`. Read computer room temperature and airflow. Use the teacher office on the same floor as the comparison room. |
| `temperature_sensor_bias.json` | `permit_office_temperature_sensor`. Read it and `permit_office_reference_sensor`. | `training_room_temperature_sensor`. Read it and `training_room_reference_sensor`. |

The reference is a separate simulated sensor with its own ID and control.
It uses the same modeled room temperature and receives no bias command.
This lets the demo compare two points without presenting them as two
independent measurements from a real room.

For each point above, use the room's `_temperature_sensor` and
`_airflow_sensor` IDs unless the case names the two points directly.
Use the signal map to look up each sensor's point name. The exporter
uses the sensor ID as the source and entity reference. The map links a
temperature sensor to its room and an airflow sensor to its outlet.
For a scheduled replay, set each delivery offset five seconds after its
observation offset, in milliseconds. This is a demo setting, not a
measured delay. Keep observation, delivery and database read times
separate. Give the exporter the checksum of the actual readings file.
The fault schedule stays with the operator's run files and outside the
agent input.

The data adds no office or training SOP. Use approved procedures when the
case has reviewed sources. Any new procedure or answer needs its own review.
Keep the current campus sources unchanged.

## Prepare and select a design

Use the [building simulation guide](check_building_simulation.md) for setup.
For each of the two profile folders, pass its `building.json` to
`python -m incident_platform.buildings generate-map` and
`python -m incident_platform.buildings generate`. Use a single recorded map
date for the run. The first command builds the map, extra links and scene;
the second writes the model and signal map. Use the same design for both
commands. The generated map holds locations and containment; extra links
describe which rooms a handler serves, which point a sensor monitors and
which parts belong to a handler. Use the existing source settings and
allowed reads when preparing an agent run.

Build and provision the FMU with the guide's commands. Keep the model,
provision record, signal map, map, scene, run data and checksums together
outside Git. Record checksums from the generated files, not from planned
outputs. Register each profile once when the named selector is available
from [the building demo work][demo]. Select the design by its name, then
select one of the four cases. The current recorder can take the named
schedule file as described in the guide.

The two profiles and eight schedules are inputs for [demo acceptance][qa].
Build time, model behavior, floor view and the joined BOPTEST-to-B3 run
belong to that check.

[weather]: https://climate.onebuilding.org/WMO_Region_2_Asia/VNM_Vietnam/index.html
[office-weather]: https://climate.onebuilding.org/WMO_Region_2_Asia/VNM_Vietnam/SVN_Southern/VNM_SVN_Ho.Chi.Minh-Tan.Son.Nhat.Intl.AP.489000_TMYx.2009-2023.zip
[training-weather]: https://climate.onebuilding.org/WMO_Region_2_Asia/VNM_Vietnam/CVN_Central/VNM_CVN_Da.Nang.Intl.AP.488550_TMYx.2009-2023.zip
[climate-rule]: https://moc.gov.vn/Images/editor/files/Quy%20Chu%E1%BA%A9n/BXD_02-2022-TT-BXD_26092022.pdf
[air]: https://tieuchuan.vsqi.gov.vn/tieuchuan/view?sohieu=TCVN%2B5687%3A2024
[fire]: https://moc.gov.vn/vn/Pages/chitiettin.aspx?ChuyenmucID=1196&IDNews=97494
[access]: https://congbao.chinhphu.vn/van-ban/thong-tu-so-06-2024-tt-bxd-42501/51309.htm
[demo]: https://github.com/Thien-lee-44/smart-incident-management-system/issues/368
[qa]: https://github.com/Thien-lee-44/smart-incident-management-system/issues/370
