using System;
using System.Reflection;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;

namespace GangFight.Editor
{
    [InitializeOnLoad]
    public static class VerifyPlayableBots
    {
        private const string Pending = "GangFightVerifyPlayableBots";
        private static Arena arena;
        private static int stage, advanceAt;

        static VerifyPlayableBots()
        {
            if (SessionState.GetBool(Pending, false))
                EditorApplication.update += CheckPlayMode;
        }

        public static void Run()
        {
            EditorSceneManager.OpenScene("Assets/GangFight/Scenes/Play.unity");
            SessionState.SetBool(Pending, true);
            EditorApplication.update -= CheckPlayMode;
            EditorApplication.update += CheckPlayMode;
            EditorApplication.EnterPlaymode();
        }

        private static void CheckPlayMode()
        {
            if (!Application.isPlaying)
                return;
            try
            {
                if (arena == null)
                {
                    var hud = UnityEngine.Object.FindFirstObjectByType<PlayHud>();
                    if (!hud)
                        return;
                    var field = typeof(PlayHud).GetField("arena", BindingFlags.Instance | BindingFlags.NonPublic);
                    arena = (Arena)field.GetValue(hud);
                    Require(arena.RivalRole == "passive", "The play scene did not start with the default practice dummy.");
                    Require(arena.Count == 2 && arena.FanStrength > 0, "Interactive duel layout did not boot.");
                    Time.timeScale = 4;
                    Switch("model:Champion");
                    return;
                }
                if (arena.Tick < advanceAt)
                    return;

                switch (stage)
                {
                    case 1:
                        Switch("model:Lstm128");
                        break;
                    case 2:
                        int previous = arena.Round;
                        arena.Restart();
                        Require(arena.Round == previous + 1 && arena.RivalRole == "model:Lstm128",
                            "Restart did not keep the selected recurrent bot.");
                        Mark();
                        break;
                    case 3:
                        Switch("edge");
                        break;
                    case 4:
                        Switch("model:Champion");
                        break;
                    default:
                        Debug.Log("GANGFIGHT_PLAYABLE_BOTS_OK");
                        Finish(0);
                        break;
                }
            }
            catch (Exception error)
            {
                Debug.LogException(error);
                Finish(1);
            }
        }

        private static void Switch(string role)
        {
            int previous = arena.Round;
            arena.SetRival(role);
            Require(arena.RivalRole == role && arena.Round == previous + 1, "Rival switch did not start a new round.");
            Mark();
        }

        private static void Mark()
        {
            stage++;
            advanceAt = arena.Tick + 72;
            Debug.Log($"GANGFIGHT_PLAYABLE_BOT stage={stage} round={arena.Round} role={arena.RivalRole}");
        }

        private static void Require(bool condition, string message)
        {
            if (!condition)
                throw new InvalidOperationException(message);
        }

        private static void Finish(int code)
        {
            EditorApplication.update -= CheckPlayMode;
            SessionState.SetBool(Pending, false);
            EditorApplication.Exit(code);
        }
    }
}
