# Security Policy
Report vulnerabilities privately to the maintainer. Uploaded media is
treated as hostile: magic-byte validation, size/duration limits, filename
sanitization, traversal protection, restricted ffmpeg invocation, temp
file cleanup, optional API key (ODF_API_KEY) for hosted deployments.
Never execute uploaded files. See docs/security/.
