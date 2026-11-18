[Tableau Page 2 — To reduce the impact on system performance, perform Note key settings using the SMU: Consult the SMU]
| ModuleLED     | Description   | col_3                                                   |
|:--------------|:--------------|:--------------------------------------------------------|
| FRUOK         | •             | SolidGreen=Moduleisoperating normally                   |
|               | •             | Blink=Systemisstartingup                                |
|               | •             | Off=Moduleisnotoperating normally                       |
| Fault/Service | •             | SolidAmber=Faultcondition                               |
| Required      | •             | BlinkingAmber=Hardware- controlledpower-uporcacheflush/ |
|               |               | restoreerror                                            |
|               | •             | Off=Nofaultconditions                                   |

- ModuleLED: FRUOK ; Description: • ; col_3: SolidGreen=Moduleisoperating normally
- Description: • ; col_3: Blink=Systemisstartingup
- Description: • ; col_3: Off=Moduleisnotoperating normally
- ModuleLED: Fault/Service ; Description: • ; col_3: SolidAmber=Faultcondition
- ModuleLED: Required ; Description: • ; col_3: BlinkingAmber=Hardware- controlledpower-uporcacheflush/
- col_3: restoreerror
- Description: • ; col_3: Off=Nofaultconditions