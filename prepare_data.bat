@echo off
REM DeepScalper Data Preparation Script
REM This script prepares futures data from the N drive for training/testing

echo Starting DeepScalper data preparation...
echo.

REM Set default paths
set DATA_PATH=N:\pm\mcgls\data\fut\30day_test_formc
set OUTPUT_PATH=data
set START_DATE=2023-01-01
set END_DATE=2024-12-31

REM Parse command line arguments
:parse_args
if "%1"=="" goto run_preparation
if "%1"=="--data_path" (
    set DATA_PATH=%2
    shift
    shift
    goto parse_args
)
if "%1"=="--output_path" (
    set OUTPUT_PATH=%2
    shift
    shift
    goto parse_args
)
if "%1"=="--start_date" (
    set START_DATE=%2
    shift
    shift
    goto parse_args
)
if "%1"=="--end_date" (
    set END_DATE=%2
    shift
    shift
    goto parse_args
)
if "%1"=="--help" (
    echo Usage: prepare_data.bat [OPTIONS]
    echo.
    echo Options:
    echo   --data_path PATH     Path to futures data directory
    echo   --output_path PATH   Path to output directory
    echo   --start_date DATE    Start date for data processing
    echo   --end_date DATE      End date for data processing
    echo   --help               Show this help message
    echo.
    echo Default values:
    echo   --data_path %DATA_PATH%
    echo   --output_path %OUTPUT_PATH%
    echo   --start_date %START_DATE%
    echo   --end_date %END_DATE%
    echo.
    goto end
)
shift
goto parse_args

:run_preparation
echo Configuration:
echo   Data path: %DATA_PATH%
echo   Output path: %OUTPUT_PATH%
echo   Start date: %START_DATE%
echo   End date: %END_DATE%
echo.

REM Check if data path exists
if not exist "%DATA_PATH%" (
    echo ERROR: Data path does not exist: %DATA_PATH%
    echo Please check the path and try again.
    goto end
)

REM Run data preparation
echo Running data preparation...
python prepare_data_updated.py --data_path "%DATA_PATH%" --output_path "%OUTPUT_PATH%" --start_date "%START_DATE%" --end_date "%END_DATE%"

if %ERRORLEVEL% EQU 0 (
    echo.
    echo ✅ Data preparation completed successfully!
    echo.
    echo Output files created in %OUTPUT_PATH%:
    echo   - train_futures.csv
    echo   - val_futures.csv
    echo   - test_futures.csv
    echo   - event_data.csv
    echo   - combined_futures.csv
    echo.
    echo Configuration updated in config.yaml
    echo.
    echo Next steps:
    echo   1. Review the prepared data files
    echo   2. Run training: python -m src.train --config config.yaml
    echo   3. Run evaluation: python -m src.evaluate --config config.yaml --checkpoint checkpoints/best_model.pt
) else (
    echo.
    echo ❌ Data preparation failed!
    echo Check the output above for error details.
)

:end
pause
