# MaintiDoc — Fiche de Limites, Usages Autorisés et Gouvernance (Livrable 5)

## 1. Usages autorisés
- Aide documentaire multimodale pour techniciens et responsables de maintenance SAN.
- Recherche sourcée dans des manuels PDF autorisés (textes, tableaux d'états LED, schémas matériels avec OCR local).
- Consultation en lecture seule de l'historique des interventions et des tickets ouverts via MCP (`get_equipment_history`, `get_open_tickets`).
- Préparation de brouillons de tickets de maintenance soumis à **approbation humaine explicite** avant exécution de `create_ticket`.

## 2. Hors périmètre et usages interdits
- **Aucun pilotage de machine** : MaintiDoc ne se connecte à aucune interface CLI/SMU/SSH d'une baie de stockage et n'exécute aucune commande matérielle.
- **Aucun diagnostic garanti** : une ressemblance visuelle (score CLIP) ou un recouvrement textuel ne remplace jamais une inspection physique, les journaux SMU/CMMS ni les procédures de sécurité électriques/ESD.
- **Aucune création autonome de ticket** : toute création sans jeton HMAC d'approbation lié au contenu exact est bloquée côté serveur MCP.

## 3. Équipements couverts dans le corpus actuel
| Famille d'équipement | Manuels indexés | Groupes RBAC autorisés |
| :--- | :--- | :--- |
| `SAN-LAB-2000` | `SAN-MAN-001` (9 pages, FR) | `tech_n1`, `tech_n2`, `supervisor`, `admin` |
| `HPE-MSA` | `HPE-MSA-2040-UG` (90 p.), `HPE-MSA-1050-UG` (75 p.), `HPE-MSA-2060-SG` (67 p.), `HPE-MSA-TSG` (5 p.) | `tech_n1`, `tech_n2`, `supervisor`, `admin` |
| `DELL-POWERVAULT` | `DELL-MD3800F-OM` (36 p.) | `tech_n2`, `supervisor`, `admin` (restreint N2+) |

## 4. Risques identifiés et mesures d'atténuation
- **Hallucination de citations** : vérification déterministe (`CitationValidator`) vérifiant la présence de chaque `(document_id, page, element_id)` dans le paquet de preuves réellement récupéré et calculant le taux d'ancrage lexical.
- **Fuite inter-groupes (RBAC)** : filtrage appliqué à 3 niveaux (pré-recherche Qdrant, ouverture d'images via FastAPI, contrôle serveur MCP à chaque appel).
- **Injection de prompt (directe ou indirecte via PDF/OCR/MCP)** : détection et neutralisation par `PromptInjectionGuard` + isolation des extraits dans des blocs de données non fiables. L'absence d'échec dans les 20 scénarios de test ne constitue pas une garantie absolue ; une revue humaine reste obligatoire.
- **Dérive de latence / coûts GPU** : budgets codés en dur (max 3 appels MCP, max 6 appels modèle, 60 s max hors attente humaine, images <= 5 Mo).

## 5. Conditions d'utilisation et confidentialité
- Tous les utilisateurs, équipements CMMS et tickets de démonstration sont fictifs.
- Les secrets (`MAINTIDOC_SECRET_KEY`, jetons bots) sont injectés uniquement par variables d'environnement (`.env` exclu de Git).
- Le journal d'audit (`data/logs/audit.jsonl`) n'enregistre que des métadonnées techniques et événements d'accès (aucun contenu brut par défaut).
