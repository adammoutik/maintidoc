[Tableau Page 72 — Disk drive LEDs]
| Online/Activity(green)   | Fault/UID(amber/blue)         | Description                                                                                                                               |
|:-------------------------|:------------------------------|:------------------------------------------------------------------------------------------------------------------------------------------|
| On                       | Off                           | Normaloperation Thediskdriveisonline butitisnotcurrently . , active .                                                                     |
| Blinkingirregularly      | Off                           | Thediskdriveisactiveandoperatingnormally .                                                                                                |
| Off                      | Amber;blinkingregularly (1Hz) | Offline: the disk is not being accessed A predictive failure alert may . havebeenreceivedforthisdevice Furtherinvestigationisrequired . . |
| On                       | Amber;blinkingregularly (1Hz) | Online: possible I/O activity A predictive failure alert may have . beenreceivedforthisdevice Furtherinvestigationisrequired . .          |
| Blinkingirregularly      | Amber;blinkingregularly (1Hz) | Thediskdriveisactive butapredictivefailurealertmayhavebeen , receivedforthisdisk Furtherinvestigationisrequired . .                       |
| Off                      | Amber;solid1                  | Offline: no activity A failure or critical fault condition has been . identifiedforthisdisk .                                             |
| Off                      | Blue;solid                    | Offline:thediskdrivehasbeenselectedbyamanagement applicationsuchastheSMU .                                                                |
| Onorblinking             | Blue;solid                    | ThecontrollerisdrivingI/Otothedisk andithasbeenselectedby , amanagementapplicationsuchastheSMU .                                          |
| Blinkingregularly(1Hz)   | Off                           | CAUTION: Do not remove the disk drive Removing a . diskmayterminatethecurrentoperationandcausedata loss Thediskisreconstructing . .       |
| Off                      | Off                           | Eitherthereisnopower thedriveisoffline orthedriveisnot , , configured .                                                                   |

- Online/Activity(green): On ; Fault/UID(amber/blue): Off ; Description: Normaloperation Thediskdriveisonline butitisnotcurrently . , active .
- Online/Activity(green): Blinkingirregularly ; Fault/UID(amber/blue): Off ; Description: Thediskdriveisactiveandoperatingnormally .
- Online/Activity(green): Off ; Fault/UID(amber/blue): Amber;blinkingregularly (1Hz) ; Description: Offline: the disk is not being accessed A predictive failure alert may . havebeenreceivedforthisdevice Furtherinvestigationisrequired . .
- Online/Activity(green): On ; Fault/UID(amber/blue): Amber;blinkingregularly (1Hz) ; Description: Online: possible I/O activity A predictive failure alert may have . beenreceivedforthisdevice Furtherinvestigationisrequired . .
- Online/Activity(green): Blinkingirregularly ; Fault/UID(amber/blue): Amber;blinkingregularly (1Hz) ; Description: Thediskdriveisactive butapredictivefailurealertmayhavebeen , receivedforthisdisk Furtherinvestigationisrequired . .
- Online/Activity(green): Off ; Fault/UID(amber/blue): Amber;solid1 ; Description: Offline: no activity A failure or critical fault condition has been . identifiedforthisdisk .
- Online/Activity(green): Off ; Fault/UID(amber/blue): Blue;solid ; Description: Offline:thediskdrivehasbeenselectedbyamanagement applicationsuchastheSMU .
- Online/Activity(green): Onorblinking ; Fault/UID(amber/blue): Blue;solid ; Description: ThecontrollerisdrivingI/Otothedisk andithasbeenselectedby , amanagementapplicationsuchastheSMU .
- Online/Activity(green): Blinkingregularly(1Hz) ; Fault/UID(amber/blue): Off ; Description: CAUTION: Do not remove the disk drive Removing a . diskmayterminatethecurrentoperationandcausedata loss Thediskisreconstructing . .
- Online/Activity(green): Off ; Fault/UID(amber/blue): Off ; Description: Eitherthereisnopower thedriveisoffline orthedriveisnot , , configured .