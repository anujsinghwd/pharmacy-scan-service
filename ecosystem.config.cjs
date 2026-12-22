module.exports = {
  apps: [
    {
      name: 'pharmacy-scan-service',
      script: './start.sh',
      interpreter: 'bash',
      instances: 1,
      exec_mode: 'fork',
      autorestart: true,
      max_memory_restart: '2G',
      kill_timeout: 10000,
      env: {
        HOST: '127.0.0.1',
        PORT: '8100',
      },
    },
  ],
};
