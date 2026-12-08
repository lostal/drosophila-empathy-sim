using System;
using System.Globalization;
using System.IO;
using System.Text;
using UnityEngine;

namespace FlyStudy
{
    public sealed class SessionLogger
    {
        StreamWriter writer;
        string participantId = "P00";
        string studyMode = "None";
        string condition = "None";
        string behaviorSource = "None";
        string timelineId = "None";
        string buildVersion = "None";
        DateTime startUtc;
        string logPath;

        public string LogPath => logPath;

        public void Begin(
            string participantId,
            StudyMode studyMode,
            PilotCondition condition,
            string behaviorSource,
            string timelineId,
            string buildVersion)
        {
            if (writer != null) End();

            this.participantId = Sanitize(participantId);
            this.studyMode = studyMode.ToString();
            this.condition = condition.ToString();
            this.behaviorSource = Sanitize(behaviorSource);
            this.timelineId = Sanitize(timelineId);
            this.buildVersion = Sanitize(buildVersion);
            startUtc = DateTime.UtcNow;

            string projectRoot = Directory.GetParent(Application.dataPath)?.FullName ?? Application.dataPath;
            string sessions = Path.Combine(projectRoot, "Sessions");
            Directory.CreateDirectory(sessions);

            logPath = Path.Combine(
                sessions,
                $"{this.participantId}_{this.studyMode}_{this.condition}_{DateTime.Now:yyyyMMdd_HHmmss}.csv");

            writer = new StreamWriter(logPath, false, new UTF8Encoding(false)) { AutoFlush = true };
            writer.WriteLine("timestamp_iso,elapsed_ms,participant_id,study_mode,condition,behavior_source,timeline_id,event,detail");
            Log("session_start", $"unity={Application.unityVersion}; product={Application.productName}; build={this.buildVersion}");
        }

        public void Log(string eventName, string detail = "")
        {
            if (writer == null) return;

            double elapsed = (DateTime.UtcNow - startUtc).TotalMilliseconds;
            writer.WriteLine(string.Join(",", new[]
            {
                Escape(DateTime.UtcNow.ToString("o", CultureInfo.InvariantCulture)),
                elapsed.ToString("F0", CultureInfo.InvariantCulture),
                Escape(participantId),
                Escape(studyMode),
                Escape(condition),
                Escape(behaviorSource),
                Escape(timelineId),
                Escape(eventName),
                Escape(detail)
            }));
        }

        public void End()
        {
            if (writer == null) return;
            Log("session_end");
            writer.Flush();
            writer.Dispose();
            writer = null;
        }

        static string Escape(string value)
        {
            if (string.IsNullOrEmpty(value)) return string.Empty;
            bool quotes = value.IndexOfAny(new[] { ',', '"', '\n', '\r' }) >= 0;
            value = value.Replace("\"", "\"\"");
            return quotes ? "\"" + value + "\"" : value;
        }

        static string Sanitize(string value)
        {
            if (string.IsNullOrWhiteSpace(value)) return "unknown";
            foreach (char c in Path.GetInvalidFileNameChars()) value = value.Replace(c, '_');
            return value.Trim().Replace(' ', '_');
        }
    }
}
