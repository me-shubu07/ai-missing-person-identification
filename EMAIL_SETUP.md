# Email Configuration Setup Guide

## Quick Fix for "SMTP not configured" Error

The application now supports email notifications when a match is detected. To enable this feature, you need to configure your SMTP settings.

### Option 1: Using Gmail (Recommended)

1. **Enable 2-Step Verification** on your Google Account:
   - Go to https://myaccount.google.com/security
   - Enable 2-Step Verification if not already enabled

2. **Generate an App Password**:
   - Visit: https://myaccount.google.com/apppasswords
   - Select "Mail" and your device
   - Click "Generate"
   - Copy the 16-character password (e.g., `abcd efgh ijkl mnop`)

3. **Edit the `.env` file** in this directory:
   ```
   SMTP_HOST=smtp.gmail.com
   SMTP_PORT=587
   SMTP_USER=your_email@gmail.com
   SMTP_PASS=abcd efgh ijkl mnop  # Your 16-char app password (no spaces)
   FROM_EMAIL=your_email@gmail.com
   ```

### Option 2: Using Outlook/Hotmail

```
SMTP_HOST=smtp-mail.outlook.com
SMTP_PORT=587
SMTP_USER=your_email@outlook.com
SMTP_PASS=your_password
FROM_EMAIL=your_email@outlook.com
```

### Option 3: Using Yahoo Mail

1. Generate an App Password from Yahoo Account Security
2. Configure:
   ```
   SMTP_HOST=smtp.mail.yahoo.com
   SMTP_PORT=587
   SMTP_USER=your_email@yahoo.com
   SMTP_PASS=your_app_password
   FROM_EMAIL=your_email@yahoo.com
   ```

### Important Notes

- **Remove spaces** from app passwords when entering them
- Keep your `.env` file private (it's already in .gitignore)
- The `.env.example` file shows all available options
- If you don't configure SMTP, the app will work but won't send emails

### After Configuration

1. Restart the Flask server:
   ```powershell
   python app.py
   ```

2. Test by registering a missing person with an email address
3. When a match is detected, you'll receive an email notification

### Troubleshooting

- **Gmail**: Make sure you're using an App Password, not your regular password
- **Firewall**: Ensure port 587 is not blocked
- **Authentication**: Some providers require enabling "Less secure apps" or using App Passwords
- **Check the result**: Email delivery status is returned with each job result (`email_sent`, `email_error`); credentials and recipient addresses are never printed to the console
