@echo off
rem OpenBoostLLM : lanceur Windows (double-clic) / Windows launcher (double-click)
setlocal
cd /d "%~dp0"
rem Verifications (et question eventuelle) dans cette fenetre, puis lancement sans console.
py -3 --version >nul 2>&1 && (py -3 openboostllm.py --prepare && start "" pyw -3 openboostllm.py %* & goto :end)
python --version >nul 2>&1 && (python openboostllm.py --prepare && start "" pythonw openboostllm.py %* & goto :end)

echo.
echo   OpenBoostLLM : Python 3 est introuvable / Python 3 was not found.
echo.
where winget >nul 2>&1 || goto :page
choice /c ON /m "  Installer Python maintenant ? / Install Python now? (O = oui/yes, N = non/no)"
if errorlevel 2 goto :page
winget install -e --id Python.Python.3.13 --scope user --accept-source-agreements --accept-package-agreements
echo.
echo   Relancez OpenBoostLLM.bat une fois l'installation terminee.
echo   Start OpenBoostLLM.bat again once the installation is done.
echo.
pause
goto :end

:page
start "" https://www.python.org/downloads/windows/
echo   Installez Python 3 en cochant "Add python.exe to PATH", puis relancez OpenBoostLLM.bat.
echo   Install Python 3, ticking "Add python.exe to PATH", then start OpenBoostLLM.bat again.
echo.
pause

:end
endlocal
