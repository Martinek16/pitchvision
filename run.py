import uvicorn

if __name__ == "__main__":
    print("Starting PitchVision at http://localhost:8000 ...")
    uvicorn.run("app.main:app", app_dir="backend", host="127.0.0.1", port=8000, reload=True)
