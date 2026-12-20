# FastAPI

Run the local service and visit [Swagger](http://localhost:7860/docs) or /openapi.json. GitHub Pages has no server endpoints.

|Method|Route|Result|
|---|---|---|
|GET|/health|Process health|
|GET|/api/model-info|Independent availability and revision|
|GET|/api/samples|List of sample titles, URLs and modes|
|POST|/api/count|Detection only. All categories default to unable to assess|
|POST|/api/analyze|Detection, automatic padded crops and screening if available|
|POST|/api/health-screen|One whole individual close-up, quality and optional classification|

~~~sh
curl -F file=@samples/group.jpg http://127.0.0.1:7860/api/analyze
curl -F file=@samples/indicators.jpg http://127.0.0.1:7860/api/health-screen
~~~

Send one multipart file with Content-Length, correct JPEG, PNG or WebP MIME type, at most 12 MiB and 24 million pixels. Width and height refer to the EXIF-oriented photo, with exclusive right and bottom bounds. Output is JSON. The UI renders boxes, crops and downloads locally. Close-up results are nested in the chosen record and supersede its initial category for the exported summary. IDs apply to one analysis only.

Expect 403 on cross-site browser submissions, 411 for missing request length, 413 for size, 415 for mismatch, 422 for invalid data or inadequate tray detail, 429 for busy workers and 503 for missing required weights. At most two concurrent POST handlers per worker. Temporary multipart files are closed after use. For internet-facing API deployments also cap body size, rate and time at a reverse proxy. No wildcard CORS or image logging.

