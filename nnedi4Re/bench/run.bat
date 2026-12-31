@echo off
rem needs AVSMeter64.exe in this folder or in PATH
for %%f in (0*.avs) do AVSMeter64.exe "%%f"
pause
