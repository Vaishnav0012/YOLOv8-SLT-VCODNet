# Railway Deployment Guide

This guide explains how to deploy the SLT-Net video segmentation API to Railway.

## Prerequisites

1. GitHub account (repo must be public or connected to Railway)
2. Railway account (https://railway.app)
3. Docker installed locally (optional, for testing)

## Deployment Steps

### Option 1: Deploy via Railway Dashboard (Recommended)

1. Go to https://railway.app and sign in
2. Click "New Project" → "Deploy from GitHub repo"
3. Select **Vaishnav0012/SLT-VCODNet**
4. Railway will auto-detect the Dockerfile
5. Set environment variables (if needed)
6. Click "Deploy"

### Option 2: Deploy via Railway CLI

```bash
# Install Railway CLI
npm install -g @railway/cli

# Login to Railway
railway login

# Navigate to project
cd /path/to/SLT-Net-master

# Link to Railway project
railway link

# Deploy
railway up
```

## Environment Variables

No required environment variables, but you can customize:

```
PORT=8000          # API port (auto-set by Railway)
SLT_API_PORT=8000  # Model API port
```

## Testing the Deployment

Once deployed, Railway will provide a public URL:

```bash
# Health check
curl https://your-railway-app.railway.app/health

# Inference endpoint
curl -X POST "https://your-railway-app.railway.app/predict" \
  -F "file=@video.mp4"
```

## Available Endpoints

- `GET /` - API info
- `GET /health` - Health check
- `POST /predict` - Upload video and run inference
- `GET /download/{filename}` - Download result
- `GET /docs` - Interactive API documentation

## Troubleshooting

### Deployment fails with "memory exceeded"
- Railway free tier: 0.5 GB RAM (may be insufficient for model)
- Upgrade to paid plan or use smaller model checkpoint

### Inference is slow
- Model loading is normal (~30-60s on first request)
- Subsequent requests are faster
- Consider model quantization for faster inference

### Files not found
- Ensure checkpoint path exists: `snapshot/MoCA_fast30_20/Net_epoch_best.pth`
- Upload sample videos to test

## Port Configuration

Railway auto-assigns a PORT environment variable. The Dockerfile and `railway.json` handle this automatically.

## Monitoring

View logs in Railway dashboard:
1. Go to your project
2. Click "Deployments"
3. Select active deployment
4. View real-time logs

## File Structure for Deployment

```
SLT-Net-master/
├── app_api.py                    # FastAPI app
├── run_user_video.py             # Inference pipeline
├── requirements.txt              # Python dependencies
├── Dockerfile                    # Container config
├── .dockerignore                 # Docker build exclusions
├── railway.json                  # Railway config
├── README.md                     # Original project readme
├── lib/                          # Model libraries
├── snapshot/                     # Pre-trained weights
├── dataloaders/                  # Data utilities
└── utils/                        # Helper utilities
```

## Next Steps

1. Commit these files to GitHub
2. Push changes to your repo
3. Deploy via Railway dashboard
4. Test endpoints with sample video

For more help, visit: https://docs.railway.app/
